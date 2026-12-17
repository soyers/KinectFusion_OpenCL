#ifndef KINFU_TESTS_SYNTHETIC_SCENE_HPP
#define KINFU_TESTS_SYNTHETIC_SCENE_HPP

// Analytic test scene: two spheres in front of a plane. Depth maps are rendered exactly by ray
// casting, so reconstructions and pose estimates can be compared against ground truth.
//
// Scene coordinates: the camera looks along +z, x to the right, y down (OpenCV convention).

#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core/core.hpp>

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
        return {fx / factor, fy / factor, cx / factor, cy / factor, width / factor, height / factor};
    }
};

struct Rendering {
    cv::Mat depth;   // CV_32FC1, depth along the camera z axis in meters, NaN where nothing is hit
    cv::Mat color;   // CV_32FC3, BGR in [0, 1]
};

// Renders the scene for a camera with pose cameraToScene (4x4 rigid transform).
// Hits farther away than maxDepth are reported as invalid.
inline Rendering render(const Scene& scene, const Intrinsics& intr, const Eigen::Matrix4f& cameraToScene,
                        float maxDepth = 10.f)
{
    Rendering result;
    result.depth = cv::Mat(intr.height, intr.width, CV_32FC1, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    result.color = cv::Mat(intr.height, intr.width, CV_32FC3, cv::Scalar(0.f, 0.f, 0.f));

    const Eigen::Matrix3f rot = cameraToScene.topLeftCorner<3, 3>();
    const Eigen::Vector3f origin = cameraToScene.topRightCorner<3, 1>();

    for (int v = 0; v < intr.height; ++v) {
        for (int u = 0; u < intr.width; ++u) {
            // Ray with unit z component in camera coordinates, so the ray parameter is the depth
            const Eigen::Vector3f dirCam((u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.f);
            const Eigen::Vector3f dir = rot * dirCam;

            float best = std::numeric_limits<float>::infinity();
            Eigen::Vector3f color(0.f, 0.f, 0.f);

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
                }
            }

            if (std::fabs(dir.z()) > 1e-6f) {
                const float t = (scene.planeZ - origin.z()) / dir.z();
                if (t > 0.f && t < best) {
                    best = t;
                    color = scene.planeColorBGR;
                }
            }

            if (std::isfinite(best) && best <= maxDepth) {
                result.depth.at<float>(v, u) = best;
                result.color.at<cv::Vec3f>(v, u) = cv::Vec3f(color.x(), color.y(), color.z());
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

// Small hand held like camera motion in front of the scene, starting at distance 1 m
inline std::vector<Eigen::Matrix4f> trajectory(int frames)
{
    std::vector<Eigen::Matrix4f> poses;
    for (int i = 0; i < frames; ++i) {
        const float s = frames > 1 ? (float)i / (frames - 1) - 0.5f : 0.f;   // -0.5 .. 0.5
        poses.push_back(makePose(4.f * s, -2.f * s, Eigen::Vector3f(0.08f * s, 0.03f * s, -1.0f + 0.04f * s)));
    }
    return poses;
}

} // namespace synthetic

#endif
