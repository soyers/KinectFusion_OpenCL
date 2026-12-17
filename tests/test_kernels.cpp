// Tests of the individual OpenCL kernels. They run on any OpenCL 1.2 device, in CI on PoCL (CPU).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "clBuffer.hpp"
#include "kernelExecutors.hpp"
#include "raycaster.hpp"
#include "test_common.hpp"
#include "timer.hpp"
#include "tsdf.hpp"

using testing_helpers::sharedFrame;

namespace
{
const float kNaN = std::numeric_limits<float>::quiet_NaN();

Eigen::Matrix3f intrinsics(float f, float cx, float cy)
{
    Eigen::Matrix3f k;
    k << f, 0.f, cx,
         0.f, f, cy,
         0.f, 0.f, 1.f;
    return k;
}

struct Vec3
{
    float x, y, z;
};

Vec3 at(clBuffer<cl_float>& planes, size_t pixel, size_t nPixels)
{
    const float* d = planes.hostBuffer();
    return {d[pixel], d[pixel + nPixels], d[pixel + 2 * nPixels]};
}

// Fills a depth buffer, runs the vertex map kernel on it (which also marks invalid depth as NaN)
void uploadDepth(clBuffer<cl_float>& depth, clBuffer<cl_float>& vertices, const std::vector<float>& values, const Eigen::Matrix3f& k, float depthTrunc, cl_uint w, cl_uint h)
{
    std::copy(values.begin(), values.end(), depth.hostBuffer());
    depth.upload();
    calculateVertexMap(sharedFrame(), vertices.deviceBuffer(), depth.deviceBuffer(), convertEigen(Eigen::Matrix3f(k.inverse())), depthTrunc, w, h);
}

float voxelZ(cl_uint idx, cl_uint res, float size)
{
    return idx * (size / res) - size / 2;
}
}

TEST(Kernels, AllKernelsBuild)
{
    OpenclFrame& frame = sharedFrame();
    for (const char* name : {"vertexMap_kernel", "normalMap_kernel", "tsdfIntegration_kernel",
                             "raycastVolume_kernel", "mipmap_kernel", "transformVertNorm_kernel"})
    {
        EXPECT_NE(frame.kernel(name), (cl_kernel)NULL) << name;
    }
    EXPECT_THROW(frame.kernel("does_not_exist"), std::runtime_error);
}

TEST(Kernels, VertexMapBackprojectsAndInvalidatesDepth)
{
    const cl_uint w = 8, h = 6;
    const Eigen::Matrix3f k = intrinsics(10.f, 4.f, 3.f);
    std::vector<float> depthValues(w * h, 1.5f);
    depthValues[0] = 0.f;        // no measurement
    depthValues[1] = kNaN;
    depthValues[2] = 5.f;        // beyond truncation
    depthValues[3] = 0.005f;     // too close

    clBuffer<cl_float> depth(sharedFrame(), w * h);
    clBuffer<cl_float> vertices(sharedFrame(), w * h * 3);
    uploadDepth(depth, vertices, depthValues, k, 3.f, w, h);
    depth.download();
    vertices.download();

    for (cl_uint i = 0; i < 4; ++i)
    {
        EXPECT_TRUE(std::isnan(depth.hostBuffer()[i])) << i;
        EXPECT_TRUE(std::isnan(at(vertices, i, w * h).z)) << i;
    }
    for (cl_uint y = 0; y < h; ++y)
    {
        for (cl_uint x = (y == 0 ? 4 : 0); x < w; ++x)
        {
            const Vec3 v = at(vertices, x + w * y, w * h);
            EXPECT_NEAR(v.x, (x - 4.f) / 10.f * 1.5f, 1e-5f);
            EXPECT_NEAR(v.y, (y - 3.f) / 10.f * 1.5f, 1e-5f);
            EXPECT_NEAR(v.z, 1.5f, 1e-6f);
        }
    }
}

TEST(Kernels, NormalMapOfPlanes)
{
    const cl_uint w = 16, h = 12;
    const Eigen::Matrix3f k = intrinsics(20.f, 8.f, 6.f);
    clBuffer<cl_float> depth(sharedFrame(), w * h);
    clBuffer<cl_float> vertices(sharedFrame(), w * h * 3);
    clBuffer<cl_float> normals(sharedFrame(), w * h * 3);

    // Plane z = a * x + c in camera coordinates, its normal is (-a, 0, 1) (pointing away from the camera)
    for (float a : {0.f, 0.5f, -0.8f})
    {
        const float c = 2.f;
        std::vector<float> values(w * h);
        for (cl_uint y = 0; y < h; ++y)
            for (cl_uint x = 0; x < w; ++x)
                values[x + w * y] = c / (1.f - a * (x - 8.f) / 20.f);
        uploadDepth(depth, vertices, values, k, 10.f, w, h);
        calculateNormalMap(sharedFrame(), normals.deviceBuffer(), vertices.deviceBuffer(), 0.3f, w, h);
        normals.download();

        const float len = std::sqrt(a * a + 1.f);
        for (cl_uint i = 0; i < w * h; ++i)
        {
            const Vec3 n = at(normals, i, w * h);
            EXPECT_NEAR(n.x, -a / len, 1e-3f) << "a=" << a << " pixel " << i;
            EXPECT_NEAR(n.y, 0.f, 1e-3f) << "a=" << a << " pixel " << i;
            EXPECT_NEAR(n.z, 1.f / len, 1e-3f) << "a=" << a << " pixel " << i;
        }
    }
}

namespace
{
// Integrates a fronto-parallel plane at depth planeDepth seen by a camera at the origin
struct PlaneSetup
{
    static constexpr cl_uint w = 64, h = 48;
    Eigen::Matrix3f k = intrinsics(40.f, 32.f, 24.f);
    clBuffer<cl_float> depth{sharedFrame(), w * h};
    clBuffer<cl_float> color{sharedFrame(), w * h * 3};
    clBuffer<cl_float> vertices{sharedFrame(), w * h * 3};

    explicit PlaneSetup(float planeDepth)
    {
        uploadDepth(depth, vertices, std::vector<float>(w * h, planeDepth), k, 10.f, w, h);
        for (size_t i = 0; i < w * h * 3; ++i)
            color.hostBuffer()[i] = (i < w * h) ? 0.9f : ((i < 2 * w * h) ? 0.4f : 0.2f);
        color.upload();
    }

    void integrate(tsdf& volume, float trunc, float maxWeight, const Eigen::Matrix4f& cameraToWorld = Eigen::Matrix4f::Identity())
    {
        volume.integrate(depth.deviceBuffer(), color.deviceBuffer(), k, Eigen::Matrix4f(cameraToWorld.inverse()), trunc, trunc, maxWeight,
                         w, h, volume.volumeRes(), volume.volumeSize());
    }
};
}

TEST(Kernels, TsdfIntegrationOfPlaneMatchesDefinition)
{
    const cl_uint res = 32;
    const float size = 2.f, trunc = 0.1f, planeDepth = 0.5f;
    tsdf volume(sharedFrame(), res, size);
    PlaneSetup plane(planeDepth);
    plane.integrate(volume, trunc, 128.f);

    volume.valuesBuffer().download();
    volume.weightsBuffer().download();
    volume.colorsBuffer().download();
    const float* values = volume.valuesBuffer().hostBuffer();
    const float* weights = volume.weightsBuffer().hostBuffer();
    const float* colors = volume.colorsBuffer().hostBuffer();

    // The voxel column through the optical axis projects exactly onto the principal point
    const cl_uint n = res * res * res;
    int updated = 0;
    for (cl_uint z = 0; z < res; ++z)
    {
        const cl_uint idx = res / 2 + res * (res / 2 + res * z);
        const float sdf = voxelZ(z, res, size) - planeDepth;
        float expectedValue = kNaN, expectedWeight = 0.f;
        if (voxelZ(z, res, size) >= 0.01f && sdf <= trunc)
        {
            expectedWeight = sdf > 0.f ? 1.f - sdf / trunc : 1.f;
            expectedValue = sdf > 0.f ? sdf / trunc : std::max(-1.f, sdf / trunc);
            ++updated;
            EXPECT_NEAR(colors[idx], 0.9f, 1e-5f);
            EXPECT_NEAR(colors[idx + n], 0.4f, 1e-5f);
            EXPECT_NEAR(colors[idx + 2 * n], 0.2f, 1e-5f);
        }
        if (std::isnan(expectedValue))
            EXPECT_TRUE(std::isnan(values[idx])) << "unobserved voxel z=" << z << " has value " << values[idx];
        else
            EXPECT_NEAR(values[idx], expectedValue, 1e-5f) << "z=" << z;
        EXPECT_NEAR(weights[idx], expectedWeight, 1e-5f) << "z=" << z;
    }
    EXPECT_GT(updated, 5);
}

TEST(Kernels, TsdfZeroWeightSampleDoesNotPoisonVoxel)
{
    // Voxel (4, 4, 6) of an 8^3 volume of 2 m lies exactly at (0, 0, 0.5) and projects onto pixel (8, 8).
    // With depth 0.25 and truncation 0.25 its sdf equals the truncation and the sample weight is 0.
    const cl_uint res = 8, w = 16, h = 16;
    const float size = 2.f, trunc = 0.25f;
    const Eigen::Matrix3f k = intrinsics(16.f, 8.f, 8.f);
    tsdf volume(sharedFrame(), res, size);
    clBuffer<cl_float> depth(sharedFrame(), w * h);
    clBuffer<cl_float> color(sharedFrame(), w * h * 3);
    color.fillHost(0.5f);
    color.upload();
    const cl_uint idx = 4 + res * (4 + res * 6);

    auto integrateDepth = [&](float d) {
        depth.fillHost(d);
        depth.upload();
        volume.integrate(depth.deviceBuffer(), color.deviceBuffer(), k, Eigen::Matrix4f::Identity(), trunc, trunc, 128.f, w, h, res, size);
        volume.valuesBuffer().download();
        volume.weightsBuffer().download();
        volume.colorsBuffer().download();
        // Every observed voxel has a valid distance and color
        for (cl_uint i = 0; i < res * res * res; ++i)
        {
            if (volume.weightsBuffer().hostBuffer()[i] > 0.f)
            {
                ASSERT_FALSE(std::isnan(volume.valuesBuffer().hostBuffer()[i])) << "voxel " << i;
                ASSERT_FALSE(std::isnan(volume.colorsBuffer().hostBuffer()[i])) << "voxel " << i;
            }
        }
    };

    integrateDepth(0.25f);
    // The zero weight sample leaves the voxel unobserved
    EXPECT_EQ(volume.weightsBuffer().hostBuffer()[idx], 0.f);
    EXPECT_TRUE(std::isnan(volume.valuesBuffer().hostBuffer()[idx]));

    // A later measurement (sdf 0.05, weight 0.8) defines the voxel
    integrateDepth(0.45f);
    EXPECT_NEAR(volume.weightsBuffer().hostBuffer()[idx], 0.8f, 1e-5f);
    EXPECT_NEAR(volume.valuesBuffer().hostBuffer()[idx], 0.2f, 1e-5f);
    EXPECT_NEAR(volume.colorsBuffer().hostBuffer()[idx], 0.5f, 1e-5f);
}

TEST(Kernels, TsdfWeightsAreLimitedToMaxWeight)
{
    const cl_uint res = 32;
    tsdf volume(sharedFrame(), res, 2.f);
    PlaneSetup plane(0.5f);
    for (int i = 0; i < 10; ++i)
        plane.integrate(volume, 0.1f, 3.f);

    volume.weightsBuffer().download();
    volume.valuesBuffer().download();
    const float* weights = volume.weightsBuffer().hostBuffer();
    float maxWeight = 0.f;
    for (cl_uint i = 0; i < res * res * res; ++i)
        maxWeight = std::max(maxWeight, weights[i]);
    EXPECT_FLOAT_EQ(maxWeight, 3.f);

    // Voxels in front of the surface get weight 1 per frame and saturate
    const cl_uint idx = res / 2 + res * (res / 2 + res * (res / 2 + 2));
    EXPECT_FLOAT_EQ(weights[idx], 3.f);
    EXPECT_FLOAT_EQ(volume.valuesBuffer().hostBuffer()[idx], -1.f);
}

TEST(Kernels, RaycastRecoversIntegratedPlane)
{
    const cl_uint res = 64;
    const float size = 2.f, planeDepth = 0.6f;
    tsdf volume(sharedFrame(), res, size);
    PlaneSetup plane(planeDepth);
    for (int i = 0; i < 3; ++i)
        plane.integrate(volume, 0.1f, 128.f);

    raycaster rc(sharedFrame(), PlaneSetup::w, PlaneSetup::h, plane.k);
    rc.raycastVolume(volume, Eigen::Matrix4f::Identity());
    rc.depthMapBuffer().download();
    rc.normalMapBuffer().download();
    rc.colorMapBuffer().download();
    rc.vertexMapBuffer().download();

    const size_t n = PlaneSetup::w * PlaneSetup::h;
    const float voxelSize = size / res;
    // At the border of the camera frustum observed voxels are next to voxels that were never
    // updated. Those must not shift the surface (with an initial value of -1 the error was more
    // than one voxel), but the estimate there is less precise than in the interior.
    const cl_uint border = 4;
    int interiorHits = 0, interior = 0, borderHits = 0, normals = 0;
    float maxInteriorError = 0.f, maxBorderError = 0.f;
    for (size_t i = 0; i < n; ++i)
    {
        const cl_uint x = i % PlaneSetup::w, y = i / PlaneSetup::w;
        const bool isInterior = !(x < border || y < border || x + border >= PlaneSetup::w || y + border >= PlaneSetup::h);
        if (isInterior) ++interior;
        const float d = rc.depthMapBuffer().hostBuffer()[i];
        if (std::isnan(d)) continue;
        const float error = std::fabs(d - planeDepth);
        if (isInterior)
        {
            ++interiorHits;
            maxInteriorError = std::max(maxInteriorError, error);
        }
        else
        {
            ++borderHits;
            maxBorderError = std::max(maxBorderError, error);
        }
        EXPECT_NEAR(at(rc.vertexMapBuffer(), i, n).z, d, 1e-4f) << "pixel " << i;
        // Normals are only defined where the neighbourhood was observed completely
        const Vec3 normal = at(rc.normalMapBuffer(), i, n);
        if (!std::isnan(normal.z))
        {
            ++normals;
            EXPECT_GT(normal.z, 0.99f) << "pixel " << i;
        }
        EXPECT_NEAR(at(rc.colorMapBuffer(), i, n).x, 0.9f, 1e-3f) << "pixel " << i;
    }
    EXPECT_EQ(interiorHits, interior);
    EXPECT_GT(borderHits, 0);
    EXPECT_GE(normals, interior);
    EXPECT_LT(maxInteriorError, 0.25f * voxelSize);
    EXPECT_LT(maxBorderError, 0.5f * voxelSize);
}

TEST(Kernels, RaycastNormalsMatchAnalyticNormals)
{
    // The volume holds the exact signed distances of a tilted plane and of a sphere in front of it
    // (positive behind the surfaces, as after integration), seen by an oblique camera. The normals
    // have three significant components in the volume and in the camera frame, so swapped or
    // negated gradient components or a wrong rotation into the camera frame are noticed.
    // Integrated depth maps would add the errors of projective distances, which reach several
    // degrees at oblique views.
    const cl_uint res = 128, w = 128, h = 96;
    const float size = 2.f, voxelSize = size / res, band = 4.f * voxelSize;
    const float degree = 3.14159265f / 180.f;
    const Eigen::Vector3f planeNormal = Eigen::Vector3f(0.3f, -0.4f, 1.f).normalized();
    const float planeOffset = 0.5f;   // plane: planeNormal . x = planeOffset
    const Eigen::Vector3f center(-0.1f, 0.05f, 0.f);
    const float radius = 0.3f;
    const auto planeDistance = [&](const Eigen::Vector3f& p) { return planeNormal.dot(p) - planeOffset; };
    const auto sphereDistance = [&](const Eigen::Vector3f& p) { return radius - (p - center).norm(); };

    tsdf volume(sharedFrame(), res, size);
    float* values = volume.valuesBuffer().hostBuffer();
    for (cl_uint z = 0; z < res; ++z)
        for (cl_uint y = 0; y < res; ++y)
            for (cl_uint x = 0; x < res; ++x)
            {
                // Voxel i lies at i * voxelSize - size / 2
                const Eigen::Vector3f p = Eigen::Vector3f((float)x, (float)y, (float)z) * voxelSize - Eigen::Vector3f::Constant(size / 2);
                const float distance = std::max(planeDistance(p), sphereDistance(p));
                values[x + res * (y + res * z)] = std::max(-1.f, std::min(1.f, distance / band));
            }
    volume.valuesBuffer().upload();

    // Looks at the sphere from 1.2 m, the optical axis is 48 degrees off the plane normal
    Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
    const Eigen::Matrix3f rotation = (Eigen::AngleAxisf(30.f * degree, Eigen::Vector3f::UnitY()) *
                                      Eigen::AngleAxisf(-25.f * degree, Eigen::Vector3f::UnitX())).toRotationMatrix();
    pose.topLeftCorner<3, 3>() = rotation;
    pose.topRightCorner<3, 1>() = center - 1.2f * rotation.col(2);
    raycaster rc(sharedFrame(), w, h, intrinsics(100.f, w / 2.f, h / 2.f));
    rc.raycastVolume(volume, pose);
    rc.vertexMapBuffer().download();
    rc.normalMapBuffer().download();

    const size_t n = (size_t)w * h;
    int planePixels = 0, spherePixels = 0, nanErrors = 0;
    float maxPlaneError = 0.f, maxSphereError = 0.f;
    for (size_t i = 0; i < n; ++i)
    {
        const Vec3 vertex = at(rc.vertexMapBuffer(), i, n);
        const Vec3 normal = at(rc.normalMapBuffer(), i, n);
        // The normal is undefined (all components NaN) where the neighbourhood of the hit is
        // incomplete, here only at the volume border. Only some NaN components are an error.
        if (std::isnan(vertex.z) || (std::isnan(normal.x) && std::isnan(normal.y) && std::isnan(normal.z))) continue;
        const Eigen::Vector3f p = rotation * Eigen::Vector3f(vertex.x, vertex.y, vertex.z) + pose.topRightCorner<3, 1>();
        const bool onSphere = std::fabs(sphereDistance(p)) < std::fabs(planeDistance(p));
        // In the camera frame and pointing away from the camera, like the raycast normals
        const Eigen::Vector3f expected = rotation.transpose() * (onSphere ? Eigen::Vector3f(center - p).normalized() : planeNormal);
        // A NaN component makes the error NaN: std::clamp keeps it, and it is counted because
        // std::max below would drop it
        const float error = std::acos(std::clamp(expected.dot(Eigen::Vector3f(normal.x, normal.y, normal.z)), -1.f, 1.f)) / degree;
        if (std::isnan(error)) ++nanErrors;
        if (onSphere)
        {
            ++spherePixels;
            maxSphereError = std::max(maxSphereError, error);
        }
        else
        {
            ++planePixels;
            maxPlaneError = std::max(maxPlaneError, error);
        }
    }
    // The sphere covers about 2090 pixels, the plane fills most of the rest inside the volume
    EXPECT_GT(spherePixels, 2000);
    EXPECT_GT(planePixels, 4000);
    EXPECT_LT(maxPlaneError, 1.f);
    EXPECT_LT(maxSphereError, 1.f);
    EXPECT_EQ(nanErrors, 0);
}

TEST(Kernels, RaycastTerminatesForEveryRayDirection)
{
    // Rays whose direction has only negative components never exceeded the upper volume bounds,
    // the original loop condition only checked those and never terminated.
    const cl_uint res = 32, w = 16, h = 12;
    tsdf volume(sharedFrame(), res, 2.f);
    raycaster rc(sharedFrame(), w, h, intrinsics(100.f, 8.f, 6.f));

    const Eigen::Vector3f viewDirs[] = {
        Eigen::Vector3f(-1.f, -1.f, -1.f), Eigen::Vector3f(0.f, 0.f, -1.f), Eigen::Vector3f(1.f, 1.f, 1.f), Eigen::Vector3f(-1.f, 0.f, 0.f)};
    for (const Eigen::Vector3f& dir : viewDirs)
    {
        for (float distance : {0.f, 3.f})
        {
            Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
            pose.topLeftCorner<3, 3>() = Eigen::Quaternionf::FromTwoVectors(Eigen::Vector3f::UnitZ(), dir.normalized()).toRotationMatrix();
            // distance 3: camera outside of the volume looking away from it
            pose.topRightCorner<3, 1>() = distance * dir.normalized();
            rc.raycastVolume(volume, pose);
            rc.depthMapBuffer().download();
            for (cl_uint i = 0; i < w * h; ++i)
                EXPECT_TRUE(std::isnan(rc.depthMapBuffer().hostBuffer()[i]));
        }
    }
}

TEST(Kernels, MipmapAveragesValidDepthOnly)
{
    const cl_uint w = 4, h = 4, radius = 2;   // output size, input is 8x8
    const cl_uint kernelSize = 2 * radius + 1;
    std::vector<float> gauss(kernelSize * kernelSize);
    float sum = 0.f;
    for (cl_uint y = 0; y < kernelSize; ++y)
        for (cl_uint x = 0; x < kernelSize; ++x)
        {
            const float dx = (float)x - radius, dy = (float)y - radius;
            gauss[x + kernelSize * y] = std::exp(-(dx * dx + dy * dy) / 2.f);
            sum += gauss[x + kernelSize * y];
        }
    for (float& g : gauss) g /= sum;

    clBuffer<cl_float> gaussBuffer(sharedFrame(), gauss.size(), gauss.data());
    clBuffer<cl_float> in(sharedFrame(), 4 * w * h);
    clBuffer<cl_float> out(sharedFrame(), w * h);

    // Constant depth with holes: the result must stay constant (weights are renormalized)
    in.fillHost(2.f);
    in.hostBuffer()[1] = kNaN;
    in.hostBuffer()[2 * w + 3] = 0.f;
    in.upload();
    mipMap(sharedFrame(), in.deviceBuffer(), out.deviceBuffer(), gaussBuffer.deviceBuffer(), 0.f, radius, w, h, 5.f);
    out.download();
    for (cl_uint i = 0; i < w * h; ++i)
        EXPECT_NEAR(out.hostBuffer()[i], 2.f, 1e-5f) << "pixel " << i;

    // Invalid center pixel stays invalid
    in.hostBuffer()[0] = kNaN;
    in.upload();
    mipMap(sharedFrame(), in.deviceBuffer(), out.deviceBuffer(), gaussBuffer.deviceBuffer(), 0.f, radius, w, h, 5.f);
    out.download();
    EXPECT_TRUE(std::isnan(out.hostBuffer()[0]));

    // Depth edges are preserved when sigmaIcp is set
    for (cl_uint y = 0; y < 2 * h; ++y)
        for (cl_uint x = 0; x < 2 * w; ++x)
            in.hostBuffer()[x + 2 * w * y] = x < w ? 1.f : 3.f;
    in.upload();
    mipMap(sharedFrame(), in.deviceBuffer(), out.deviceBuffer(), gaussBuffer.deviceBuffer(), 0.1f, radius, w, h, 5.f);
    out.download();
    for (cl_uint y = 0; y < h; ++y)
        for (cl_uint x = 0; x < w; ++x)
            EXPECT_NEAR(out.hostBuffer()[x + w * y], x < w / 2 ? 1.f : 3.f, 1e-5f) << x << "," << y;
}

TEST(Kernels, TransformVertNormAppliesRigidTransform)
{
    const cl_uint w = 2, h = 1;
    clBuffer<cl_float> vertices(sharedFrame(), w * h * 3);
    clBuffer<cl_float> normals(sharedFrame(), w * h * 3);
    const float v[] = {1.f, 0.f, 2.f, 1.f, 3.f, 0.f};   // vertices (1,2,3) and (0,1,0)
    const float nrm[] = {1.f, 0.f, 0.f, 0.f, 0.f, 1.f}; // normals (1,0,0) and (0,0,1)
    std::copy(v, v + 6, vertices.hostBuffer());
    std::copy(nrm, nrm + 6, normals.hostBuffer());
    vertices.upload();
    normals.upload();

    // 90 degrees about z and translation (1, 0, 0)
    Eigen::Matrix4f t = Eigen::Matrix4f::Identity();
    t.topLeftCorner<3, 3>() << 0, -1, 0,
                               1, 0, 0,
                               0, 0, 1;
    t(0, 3) = 1.f;
    transformVertNorm(sharedFrame(), vertices.deviceBuffer(), normals.deviceBuffer(), t, w, h);
    vertices.download();
    normals.download();

    const Vec3 v0 = at(vertices, 0, 2), v1 = at(vertices, 1, 2);
    EXPECT_NEAR(v0.x, -1.f, 1e-6f); EXPECT_NEAR(v0.y, 1.f, 1e-6f); EXPECT_NEAR(v0.z, 3.f, 1e-6f);
    EXPECT_NEAR(v1.x, 0.f, 1e-6f);  EXPECT_NEAR(v1.y, 0.f, 1e-6f); EXPECT_NEAR(v1.z, 0.f, 1e-6f);
    const Vec3 n0 = at(normals, 0, 2), n1 = at(normals, 1, 2);
    EXPECT_NEAR(n0.x, 0.f, 1e-6f); EXPECT_NEAR(n0.y, 1.f, 1e-6f); EXPECT_NEAR(n0.z, 0.f, 1e-6f);
    EXPECT_NEAR(n1.z, 1.f, 1e-6f);
}

TEST(Timer, MeasuresWallClockTime)
{
    timer t(sharedFrame());
    t.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    t.end();
    EXPECT_GE(t.measurement(), 0.05f);
    EXPECT_LT(t.measurement(), 5.f);
}
