#pragma once

// The scenes and views that the tests of the search for the camera share

#include <vector>

#include <Eigen/Core>

#include "pipeline_fixture.hpp"
#include "synthetic_scene.hpp"

namespace kinfu::test {

// The clutter scene, seen by a Kinect of half its resolution
inline SceneFixture clutterFixture()
{
    return {.scene = synthetic::clutterScene(), .camera = synthetic::Intrinsics::tum().scaled(2)};
}

inline Eigen::Matrix4f cameraAt(float x, float yawDeg, float pitchDeg = 0.f)
{
    return synthetic::makePose(yawDeg, pitchDeg, Eigen::Vector3f(x, 0.f, -1.f));
}

// A scene with groups of spheres in front of a plane, one at each of the places xs. A camera at the x of a
// group sees all of it, but not the next one 1.5 m away.
inline SceneFixture groupsFixture(const std::vector<float>& xs)
{
    SceneFixture f = clutterFixture();
    f.scene.spheres.clear();
    const Eigen::Vector3f color(0.3f, 0.5f, 0.7f);
    for (const float x : xs) {
        f.scene.spheres.push_back({Eigen::Vector3f(x - 0.25f, 0.2f, 0.1f), 0.18f, color});
        f.scene.spheres.push_back({Eigen::Vector3f(x - 0.1f, -0.3f, 0.3f), 0.15f, color});
        f.scene.spheres.push_back({Eigen::Vector3f(x + 0.2f, 0.05f, 0.f), 0.2f, color});
        f.scene.spheres.push_back({Eigen::Vector3f(x + 0.3f, -0.35f, 0.35f), 0.1f, color});
    }
    return f;
}

} // namespace kinfu::test
