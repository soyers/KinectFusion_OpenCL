#ifndef KINFU_TESTS_SYNTHETIC_SCENE_HPP
#define KINFU_TESTS_SYNTHETIC_SCENE_HPP

// Analytic test scene: spheres in front of a plane, two in the default one. Depth maps are rendered exactly by ray
// casting, so reconstructions and pose estimates can be compared against ground truth. A
// deterministic sensor noise model makes them realistic where needed.
//
// Scene coordinates: the camera looks along +z, x to the right, y down (OpenCV convention).

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>

#include "normal_sampler.hpp"

namespace synthetic {

struct Sphere {
    Eigen::Vector3f center;
    float radius;
    Eigen::Vector3f colorBGR;
};

struct Scene {
    std::vector<Sphere> spheres;
    float planeZ;               // plane z = planeZ facing the camera
    Eigen::Vector3f planeColorBGR;
    // A floor y = floorY of the same color, which meets that plane in an edge along the x axis
    std::optional<float> floorY = std::nullopt;
};

inline Scene defaultScene()
{
    Scene scene;
    scene.spheres.push_back({Eigen::Vector3f(0.f, 0.f, 0.f), 0.3f, Eigen::Vector3f(0.2f, 0.4f, 0.9f)});
    scene.spheres.push_back({Eigen::Vector3f(0.35f, -0.2f, 0.2f), 0.12f, Eigen::Vector3f(0.8f, 0.3f, 0.1f)});
    scene.planeZ = 0.5f;
    scene.planeColorBGR = Eigen::Vector3f(0.5f, 0.5f, 0.5f);
    return scene;
}

// The default scene scaled by 2 about (0, 0, -1), the point the default trajectory looks from:
// nearly the same image with twice the depths, 1.4-3 m instead of 0.7-1.5 m. Its geometry
// constrains a camera motion as well as the default scene, but the noise model's depth error,
// which grows with the squared depth, is four times as large.
inline Scene farScene()
{
    const Eigen::Vector3f center(0.f, 0.f, -1.f);
    Scene scene = defaultScene();
    for (Sphere& s : scene.spheres) {
        s.center = center + 2.f * (s.center - center);
        s.radius *= 2.f;
    }
    scene.planeZ = center.z() + 2.f * (scene.planeZ - center.z());
    return scene;
}

// Spheres of different sizes spread over the plane without a symmetry, so that every view of the scene from
// about 1.5 m in front of the plane shows several of them and determines the pose of the camera
inline Scene clutterScene()
{
    Scene scene;
    const Eigen::Vector3f color(0.3f, 0.5f, 0.7f);
    scene.spheres.push_back({Eigen::Vector3f(-0.75f, 0.2f, 0.3f), 0.12f, color});
    scene.spheres.push_back({Eigen::Vector3f(-0.55f, -0.3f, 0.25f), 0.15f, color});
    scene.spheres.push_back({Eigen::Vector3f(-0.25f, 0.3f, 0.1f), 0.2f, color});
    scene.spheres.push_back({Eigen::Vector3f(0.05f, 0.05f, 0.4f), 0.1f, color});
    scene.spheres.push_back({Eigen::Vector3f(0.15f, -0.35f, 0.3f), 0.12f, color});
    scene.spheres.push_back({Eigen::Vector3f(0.4f, 0.2f, 0.05f), 0.18f, color});
    scene.spheres.push_back({Eigen::Vector3f(0.7f, -0.35f, 0.3f), 0.14f, color});
    scene.spheres.push_back({Eigen::Vector3f(0.75f, 0.4f, 0.35f), 0.1f, color});
    scene.planeZ = 0.5f;
    scene.planeColorBGR = Eigen::Vector3f(0.5f, 0.5f, 0.5f);
    return scene;
}

struct Intrinsics {
    float fx, fy, cx, cy;
    int width, height;

    Eigen::Matrix3f matrix() const
    {
        Eigen::Matrix3f k;
        k << fx, 0.f, cx,
            0.f, fy, cy,
            0.f, 0.f, 1.f;
        return k;
    }

    // Same image geometry as the TUM fr1 sequences used by the main program
    static Intrinsics tum() { return {517.3f, 516.5f, 318.6f, 255.3f, 640, 480}; }

    // A downscaled camera for faster tests
    Intrinsics scaled(int factor) const
    {
        const float f = static_cast<float>(factor);
        return {fx / f, fy / f, cx / f, cy / f, width / factor, height / factor};
    }
};

struct Rendering {
    cv::Mat depth;   // CV_32FC1, depth along the camera z axis in meters, NaN where nothing is hit
    cv::Mat color;   // CV_32FC3, BGR in [0, 1]
    // CV_32FC3, unit surface normals in camera coordinates pointing away from the camera, NaN where
    // nothing is hit
    cv::Mat normals;
};

// Renders the scene for a camera with pose cameraToScene (4x4 rigid transform).
// Hits farther away than maxDepth are reported as invalid.
inline Rendering render(const Scene& scene, const Intrinsics& intr, const Eigen::Matrix4f& cameraToScene,
                        float maxDepth = 10.f)
{
    Rendering result;
    result.depth = cv::Mat(intr.height, intr.width, CV_32FC1, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    result.color = cv::Mat(intr.height, intr.width, CV_32FC3, cv::Scalar(0.f, 0.f, 0.f));
    const float nan = std::numeric_limits<float>::quiet_NaN();
    result.normals = cv::Mat(intr.height, intr.width, CV_32FC3, cv::Scalar(nan, nan, nan));

    const Eigen::Matrix3f rot = cameraToScene.topLeftCorner<3, 3>();
    const Eigen::Vector3f origin = cameraToScene.topRightCorner<3, 1>();

    for (int v = 0; v < intr.height; ++v) {
        for (int u = 0; u < intr.width; ++u) {
            // Ray with unit z component in camera coordinates, so the ray parameter is the depth
            const Eigen::Vector3f dirCam((static_cast<float>(u) - intr.cx) / intr.fx,
                                         (static_cast<float>(v) - intr.cy) / intr.fy, 1.f);
            const Eigen::Vector3f dir = rot * dirCam;

            float best = std::numeric_limits<float>::infinity();
            Eigen::Vector3f color(0.f, 0.f, 0.f);
            Eigen::Vector3f normal(0.f, 0.f, 0.f);

            for (const Sphere& s : scene.spheres) {
                const Eigen::Vector3f oc = origin - s.center;
                const float a = dir.dot(dir);
                const float b = 2.f * oc.dot(dir);
                const float c = oc.dot(oc) - s.radius * s.radius;
                const float disc = b * b - 4.f * a * c;
                if (disc < 0.f)
                    continue;
                const float t = (-b - std::sqrt(disc)) / (2.f * a);
                if (t > 0.f && t < best) {
                    best = t;
                    color = s.colorBGR;
                    normal = (oc + t * dir) / s.radius;
                }
            }

            const auto hitPlane = [&](int axis, float offset) {
                if (std::fabs(dir[axis]) <= 1e-6f)
                    return;
                const float t = (offset - origin[axis]) / dir[axis];
                if (t > 0.f && t < best) {
                    best = t;
                    color = scene.planeColorBGR;
                    normal = Eigen::Vector3f::Unit(axis);
                }
            };
            hitPlane(2, scene.planeZ);
            if (scene.floorY)
                hitPlane(1, *scene.floorY);

            if (std::isfinite(best) && best <= maxDepth) {
                result.depth.at<float>(v, u) = best;
                result.color.at<cv::Vec3f>(v, u) = cv::Vec3f(color.x(), color.y(), color.z());
                // Orient the normal along the viewing ray, i.e. away from the camera
                const Eigen::Vector3f n = rot.transpose() * (normal.dot(dir) < 0.f ? -normal : normal);
                result.normals.at<cv::Vec3f>(v, u) = cv::Vec3f(n.x(), n.y(), n.z());
            }
        }
    }
    return result;
}

inline Eigen::Matrix4f makePose(float yawDeg, float pitchDeg, const Eigen::Vector3f& translation)
{
    const float deg = 3.14159265358979f / 180.f;
    Eigen::Matrix3f rot = (Eigen::AngleAxisf(yawDeg * deg, Eigen::Vector3f::UnitY()) *
                           Eigen::AngleAxisf(pitchDeg * deg, Eigen::Vector3f::UnitX()))
                              .toRotationMatrix();
    Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
    pose.topLeftCorner<3, 3>() = rot;
    pose.topRightCorner<3, 1>() = translation;
    return pose;
}

// Kinect-like depth noise, deterministic for a given seed. The sensor measures disparity
// d = fb / z [px] with fb = 43.5 px m (focal length 580 px, baseline 7.5 cm); the model adds
// Gaussian noise of 0.065 px to it and quantizes it to 1/8 px, which gives depth noise of 1.5 mm
// and steps of 2.9 mm at 1 m, growing with z^2. Pixels next to a depth jump of more than 5 cm
// (or next to invalid pixels) drop out, as where the projected pattern is occluded at edges.
inline cv::Mat withSensorNoise(const cv::Mat& depth, std::uint32_t seed)
{
    const double focalTimesBaseline = 43.5;
    const double disparitySigma = 0.065;
    const double disparityStep = 0.125;
    const float edgeJump = 0.05f;

    const auto isEdge = [&](int v, int u) {
        const float z = depth.at<float>(v, u);
        const int neighbours[4][2] = {{v - 1, u}, {v + 1, u}, {v, u - 1}, {v, u + 1}};
        for (const auto& n : neighbours) {
            if (n[0] < 0 || n[0] >= depth.rows || n[1] < 0 || n[1] >= depth.cols)
                continue;
            if (!(std::fabs(depth.at<float>(n[0], n[1]) - z) <= edgeJump))
                return true;
        }
        return false;
    };

    NormalSampler normal(seed);
    cv::Mat noisy(depth.size(), CV_32FC1, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    for (int v = 0; v < depth.rows; ++v) {
        for (int u = 0; u < depth.cols; ++u) {
            const double noise = normal();
            const float z = depth.at<float>(v, u);
            if (!(z > 0.f) || isEdge(v, u))
                continue;
            const double disparity = focalTimesBaseline / z + disparitySigma * noise;
            const double quantized = std::round(disparity / disparityStep) * disparityStep;
            noisy.at<float>(v, u) = static_cast<float>(focalTimesBaseline / quantized);
        }
    }
    return noisy;
}

// Small hand held like camera motion in front of the scene, starting at distance 1 m
inline std::vector<Eigen::Matrix4f> trajectory(int frames)
{
    std::vector<Eigen::Matrix4f> poses;
    for (int i = 0; i < frames; ++i) {
        const float s =
            frames > 1 ? static_cast<float>(i) / static_cast<float>(frames - 1) - 0.5f : 0.f; // -0.5 .. 0.5
        poses.push_back(makePose(4.f * s, -2.f * s, Eigen::Vector3f(0.08f * s, 0.03f * s, -1.0f + 0.04f * s)));
    }
    return poses;
}

} // namespace synthetic

#endif
