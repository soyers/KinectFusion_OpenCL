// Tests of the relocalization of the pipeline: a camera whose tracking has failed is found where the volume
// shows what it sees, and nowhere else.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include "kinfu/pipeline.hpp"
#include "pipeline_fixture.hpp"
#include "relocalization_scenes.hpp"
#include "synthetic_scene.hpp"
#include "test_common.hpp"

namespace kinfu::test {
namespace {

// Frames with the noise of the sensor along a path of the camera
class Recording {
public:
    explicit Recording(const SceneFixture& f)
        : fixture_(f)
    {
    }

    SensorFrame operator()(const Eigen::Matrix4f& T_volume_camera)
    {
        return noisyFrame(fixture_, T_volume_camera, seed_++);
    }

private:
    SceneFixture fixture_;
    std::uint32_t seed_ = 1;
};

// Fuses frames of the camera from x = -0.2 m to 0.2 m with a yaw from -8 to 8 degrees at their poses, and one
// more that is tracked, at the last pose
void scan(Pipeline& pipeline, Recording& record)
{
    Eigen::Matrix4f pose = cameraAt(0.f, 0.f);
    for (int i = -4; i <= 4; ++i) {
        pose = cameraAt(0.05f * static_cast<float>(i), 2.f * static_cast<float>(i));
        ASSERT_TRUE(pipeline.processFrame(record(pose).view(), isometry(pose)).fused) << "frame " << i;
    }
    const FrameResult tracked = pipeline.processFrame(record(pose).view());
    ASSERT_TRUE(tracked.fused) << nameOf(tracked.status);
    EXPECT_FALSE(tracked.relocalized);
    EXPECT_EQ(tracked.timings.relocalization, 0.);
    ASSERT_EQ(pipeline.placement(), VolumePlacement::Confirmed);
}

void expectSameState(const Pipeline& a, const std::vector<std::vector<float>>& state)
{
    const std::vector<std::vector<float>> now = stateOf(a);
    ASSERT_EQ(now.size(), state.size());
    for (std::size_t i = 0; i < state.size(); ++i)
        EXPECT_TRUE(sameValues(now[i], state[i])) << "buffer " << i << " changed";
}

// The frame of a camera that moved in front of the mirrored scene: as plausible as the scene, but nowhere
// in it
SensorFrame mirrored(const SensorFrame& frame)
{
    SensorFrame result = frame;
    cv::flip(frame.depth, result.depth, 1);
    cv::flip(frame.bgr, result.bgr, 1);
    return result;
}

} // namespace

// Views that the tracking cannot reach from the last pose, the camera at x = 0.2 m with a yaw of 8
// degrees: turned back farther than it accepts (15 degrees), and back near the start of the path. The
// camera is found in the first frame of each, its pose is as exact as that of a tracked frame, and the
// next frames are tracked from there.
TEST(Relocalization, FindsACameraThatMovedTooFast)
{
    const SceneFixture f = clutterFixture();
    struct Case {
        const char* name;
        Eigen::Matrix4f pose;
    };
    for (const Case& c : {Case{"turned by 20 degrees", cameraAt(0.2f, -12.f)},
                          Case{"turned and tilted", cameraAt(0.2f, -8.f, 9.f)},
                          Case{"moved by 0.45 m to the start of the path", cameraAt(-0.25f, -4.f)}}) {
        SCOPED_TRACE(c.name);
        Recording record(f);
        Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
        ASSERT_NO_FATAL_FAILURE(scan(pipeline, record));

        const FrameResult found = pipeline.processFrame(record(c.pose).view());
        ASSERT_TRUE(found.fused) << nameOf(found.status);
        EXPECT_TRUE(found.relocalized);
        EXPECT_EQ(found.status, TrackingStatus::Ok);
        ASSERT_TRUE(found.icp.has_value());
        EXPECT_GT(found.timings.relocalization, 0.);
        EXPECT_GT(found.timings.raycast, 0.);
        const PoseError error = poseError(found.T_volume_camera, c.pose);
        std::cout << c.name << ": " << error.position * 1e3 << " mm, " << error.rotationDeg << " deg\n";
        EXPECT_LT(error.position, 5e-3);
        EXPECT_LT(error.rotationDeg, 0.3);

        const FrameResult next = pipeline.processFrame(record(c.pose).view());
        EXPECT_TRUE(next.fused) << nameOf(next.status);
        EXPECT_FALSE(next.relocalized);
        EXPECT_GT(next.timings.relocalization, 0.); // the check of its pose
    }
}

// Without the setting, the same frame stays lost
TEST(Relocalization, IsASetting)
{
    SceneFixture f = clutterFixture();
    f.settings.relocalization = false;
    Recording record(f);
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    ASSERT_NO_FATAL_FAILURE(scan(pipeline, record));
    for (int i = 0; i < 2; ++i) {
        const FrameResult result = pipeline.processFrame(record(cameraAt(0.2f, -12.f)).view());
        EXPECT_FALSE(result.fused);
        EXPECT_FALSE(result.relocalized);
        EXPECT_EQ(result.timings.relocalization, 0.);
    }
}

// Frames of the mirrored scene, of another one and of the scene without its spheres. None is fused, whatever
// the search tried: the volume, the model prediction and the pose stay, bit for bit. After them the camera is
// found again.
TEST(Relocalization, DoesNotFuseWhatTheVolumeDoesNotShow)
{
    const SceneFixture f = clutterFixture();
    Recording record(f);
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    ASSERT_NO_FATAL_FAILURE(scan(pipeline, record));
    const FrameResult last = pipeline.processFrame(record(cameraAt(0.2f, 8.f)).view());
    ASSERT_TRUE(last.fused);
    const std::vector<std::vector<float>> state = stateOf(pipeline);

    SceneFixture other = f;
    other.scene = synthetic::farScene();
    SceneFixture plane = f;
    plane.scene.spheres.clear();
    std::vector<SensorFrame> frames;
    for (const float x : {-0.2f, -0.05f, 0.1f}) {
        for (const float yaw : {-14.f, 0.f, 14.f}) {
            frames.push_back(mirrored(record(cameraAt(x, yaw, 5.f))));
            frames.push_back(noisyFrame(other, cameraAt(x, yaw), 100));
            frames.push_back(noisyFrame(plane, cameraAt(x, yaw, 5.f), 200));
        }
    }
    frames.push_back(emptyFrame(f));
    // The tracking would accept some of these frames from the last pose, which is a matter of the tracking and
    // not of the search, so the sequence starts with one that it does not
    ASSERT_FALSE(pipeline.processFrame(emptyFrame(f).view()).fused);
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const FrameResult result = pipeline.processFrame(frames[i].view());
        EXPECT_FALSE(result.fused) << "frame " << i;
        EXPECT_FALSE(result.relocalized) << "frame " << i;
        EXPECT_NE(result.status, TrackingStatus::Ok) << "frame " << i;
        EXPECT_EQ(result.T_volume_camera.matrix(), last.T_volume_camera.matrix()) << "frame " << i;
        EXPECT_GT(result.timings.relocalization, 0.) << "frame " << i;
    }
    expectSameState(pipeline, state);

    const Eigen::Matrix4f pose = cameraAt(-0.1f, -10.f);
    const FrameResult found = pipeline.processFrame(record(pose).view());
    EXPECT_TRUE(found.relocalized) << nameOf(found.status);
    EXPECT_LT(poseError(found.T_volume_camera, pose).position, 5e-3);
}

// Groups of spheres of the same shape at x = -0.75 m and 0.75 m, with bright spheres where the other one has dark ones
SceneFixture coloredGroupsFixture(bool swapped = false)
{
    SceneFixture f = groupsFixture({-0.75f, 0.75f});
    for (std::size_t i = 0; i < f.scene.spheres.size(); ++i) {
        const bool bright = ((i < f.scene.spheres.size() / 2) == (i % 2 == 0)) != swapped;
        f.scene.spheres[i].colorBGR =
            bright ? Eigen::Vector3f(0.9f, 0.85f, 0.95f) : Eigen::Vector3f(0.1f, 0.15f, 0.05f);
    }
    return f;
}

// Fuses the views from the poses
void fuseFrom(Pipeline& pipeline, const SceneFixture& f, const std::vector<Eigen::Matrix4f>& poses)
{
    for (const Eigen::Matrix4f& pose : poses)
        ASSERT_TRUE(pipeline.processFrame(f.frame(pose).view(), isometry(pose)).fused);
}

// Fuses the views from the poses, and the last one again, tracked
void scanFrom(Pipeline& pipeline, const SceneFixture& f, const std::vector<Eigen::Matrix4f>& poses)
{
    ASSERT_NO_FATAL_FAILURE(fuseFrom(pipeline, f, poses));
    const FrameResult tracked = pipeline.processFrame(f.frame(poses.back()).view());
    ASSERT_TRUE(tracked.fused) << nameOf(tracked.status);
    ASSERT_FALSE(tracked.relocalized);
}

// After a dropout the camera is back at a bare part of the plane. The model explains the frame at every place
// along it, so it is not fused at any of them.
TEST(Relocalization, DoesNotFuseAFrameThatDoesNotDetermineThePose)
{
    const SceneFixture f = groupsFixture({-0.75f});
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    ASSERT_NO_FATAL_FAILURE(scanFrom(
        pipeline, f, {cameraAt(0.75f, 0.f), cameraAt(0.6f, 0.f), cameraAt(-0.6f, 0.f), cameraAt(-0.75f, 0.f)}));
    ASSERT_FALSE(pipeline.processFrame(emptyFrame(f).view()).fused);
    for (const float x : {0.6f, 0.7f}) {
        const FrameResult result = pipeline.processFrame(f.frame(cameraAt(x, 0.f)).view());
        EXPECT_FALSE(result.fused) << "at x = " << x << ", " << (result.relocalized ? "relocalized" : "tracked");
    }
    // The other end of the path is a view that determines the pose
    const Eigen::Matrix4f pose = cameraAt(-0.7f, -16.f);
    const FrameResult found = pipeline.processFrame(f.frame(pose).view());
    EXPECT_TRUE(found.relocalized) << nameOf(found.status);
    EXPECT_LT(poseError(found.T_volume_camera, pose).position, 5e-3);
}

// During a dropout the camera moves from the edge of a group of spheres to a bare part of the plane. The
// tracking reports Ok without a motion, and the model agrees with the frame but for the few pixels of the
// spheres. But the frame determines the pose badly, and worse than the one that was tracked before the dropout,
// if one was.
TEST(Relocalization, DoesNotTrustAFrameThatDoesNotDetermineThePoseAfterAFailure)
{
    SceneFixture f = groupsFixture({-0.75f});
    const std::vector<Eigen::Matrix4f> poses = {cameraAt(-0.2f, 0.f), cameraAt(0.1f, 0.f)};
    struct Case {
        const char* name;
        bool relocalization;
        bool tracked; // whether a frame is tracked before the dropout
    };
    for (const Case& c : {Case{"without the relocalization", false, true}, Case{"with the relocalization", true, true},
                          Case{"with the relocalization, all poses given", true, false}}) {
        SCOPED_TRACE(c.name);
        f.settings.relocalization = c.relocalization;
        Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
        if (c.tracked) {
            ASSERT_NO_FATAL_FAILURE(scanFrom(pipeline, f, poses));
        } else {
            ASSERT_NO_FATAL_FAILURE(fuseFrom(pipeline, f, poses));
        }
        ASSERT_FALSE(pipeline.processFrame(emptyFrame(f).view()).fused);
        const FrameResult result = pipeline.processFrame(f.frame(cameraAt(0.6f, 0.f)).view());
        ASSERT_TRUE(result.icp.has_value());
        std::cout << c.name << ": " << nameOf(result.status) << ", ratio " << result.icp->minEigenvalueRatio << '\n';
        EXPECT_EQ(result.fused, !c.relocalization) << nameOf(result.status);
    }
}

// During a dropout the camera moves along the edge between the wall and a floor, of which the model has few frames
// or many. The tracking reports Ok without a motion, because the model looks the same everywhere along the edge.
// The noise of the model must not make the pose look determined, and it does not help that a frame was tracked there
// before: a camera that has not moved cannot be told from one that has.
TEST(Relocalization, DoesNotFuseAFrameThatCanSlideAlongAnEdge)
{
    SceneFixture f = groupsFixture({-0.75f});
    f.scene.floorY = 0.5f;
    const auto lookingDownAt = [](float x) { return cameraAt(x, 0.f, -20.f); };
    // The other end of the path is a view that determines the pose, and nothing else in the model looks like it
    const Eigen::Matrix4f determined = cameraAt(-0.75f, 0.f, -5.f);
    for (const int count : {1, 5, 25}) {
        SCOPED_TRACE(count);
        Recording record(f);
        Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
        ASSERT_TRUE(pipeline.processFrame(record(determined).view(), isometry(determined)).fused);
        for (int i = 0; i < count; ++i) {
            for (const float x : {-0.75f, 0.75f})
                ASSERT_TRUE(pipeline.processFrame(record(lookingDownAt(x)).view(), isometry(lookingDownAt(x))).fused);
        }
        ASSERT_TRUE(pipeline.processFrame(record(lookingDownAt(0.75f)).view()).fused);
        ASSERT_FALSE(pipeline.processFrame(emptyFrame(f).view()).fused);
        for (const float x : {0.65f, 0.75f}) {
            const FrameResult result = pipeline.processFrame(record(lookingDownAt(x)).view());
            ASSERT_TRUE(result.icp.has_value());
            std::cout << count << " frames, x = " << x << ": " << nameOf(result.status) << ", ratio "
                      << result.icp->minEigenvalueRatio << '\n';
            EXPECT_FALSE(result.fused) << "at x = " << x;
        }
        const FrameResult found = pipeline.processFrame(record(determined).view());
        EXPECT_TRUE(found.relocalized) << nameOf(found.status);
        EXPECT_LT(poseError(found.T_volume_camera, determined).position, 1e-2);
    }
}

// While the camera is lost, the group of spheres has moved to the place in front of the edge where the camera was
// last. There the model agrees with the frame but for the spheres, and the frame can slide along the edge. At the old
// place of the group everything agrees and the pose is determined, but the camera is not found there, 1.5 m away.
TEST(Relocalization, DoesNotFindTheCameraElsewhereWhileItCanBeAtTheLastPose)
{
    SceneFixture f = groupsFixture({-0.75f});
    SceneFixture moved = groupsFixture({0.75f});
    f.scene.floorY = moved.scene.floorY = 0.5f;
    const auto lookingDownAt = [](float x) { return cameraAt(x, 0.f, -20.f); };
    for (const int count : {1, 3, 5}) {
        SCOPED_TRACE(count);
        Recording record(f);
        Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
        for (int i = 0; i < count; ++i) {
            for (const float x : {-0.75f, 0.75f})
                ASSERT_TRUE(pipeline.processFrame(record(lookingDownAt(x)).view(), isometry(lookingDownAt(x))).fused);
        }
        ASSERT_TRUE(pipeline.processFrame(record(lookingDownAt(0.75f)).view()).fused);
        ASSERT_FALSE(pipeline.processFrame(emptyFrame(f).view()).fused);
        for (const float x : {0.72f, 0.75f}) {
            const SensorFrame frame = noisyFrame(moved, lookingDownAt(x), 1000);
            const FrameResult result = pipeline.processFrame(frame.view());
            EXPECT_FALSE(result.fused) << "at x = " << x << ", " << (result.relocalized ? "relocalized" : "tracked");
        }
    }
}

// The default scene determines the rotation about the optical axis badly, with a ratio below the limit of the search
// once the model has some frames, but it does. It is tracked on after a dropout, because it was before, also from
// farther away, where it determines the pose even less.
TEST(Relocalization, TracksAWeakSceneOnAfterAFailure)
{
    const SceneFixture f{.camera = synthetic::Intrinsics::tum().scaled(2)};
    for (const float distance : {0.f, 0.4f}) {
        SCOPED_TRACE(distance);
        std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(21);
        for (Eigen::Matrix4f& pose : poses)
            pose(2, 3) -= distance;
        Recording record(f);
        Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
        for (std::size_t i = 0; i < 12; ++i) {
            if (i == 6) {
                ASSERT_FALSE(pipeline.processFrame(emptyFrame(f).view()).fused);
            }
            const FrameResult result = pipeline.processFrame(record(poses[i]).view());
            EXPECT_TRUE(result.fused) << "frame " << i << ": " << nameOf(result.status);
            EXPECT_FALSE(result.relocalized) << "frame " << i;
            EXPECT_EQ(result.timings.relocalization > 0., i >= 6) << "frame " << i; // the check of its pose
            if (i >= 6) {
                ASSERT_TRUE(result.icp.has_value());
                EXPECT_LT(result.icp->minEigenvalueRatio, 1e-3) << "frame " << i;
            }
        }
    }
}

// Of two places of the same shape and color the camera is at the one farther from its last pose. The frame can be
// aligned at both, so it is fused at neither. If only the other one is mapped, the search takes it.
TEST(Relocalization, DoesNotChooseBetweenPlacesOfTheSameShape)
{
    const SceneFixture f = groupsFixture({-0.75f, 0.75f});
    const Eigen::Matrix4f camera = cameraAt(-0.75f, -4.f);
    const Eigen::Matrix4f sameView = cameraAt(0.75f, -4.f);
    // Three views of the place of the last pose are more similar to the frame than the one of the other place:
    // the first two, 8 cm away, and the last one turned back by 24 degrees
    std::vector<Eigen::Matrix4f> poses = {cameraAt(0.67f, -4.f), cameraAt(0.83f, -4.f), cameraAt(0.75f, 20.f)};
    for (const bool both : {false, true}) {
        SCOPED_TRACE(both ? "both places are mapped" : "one place is mapped");
        if (both)
            poses.insert(poses.begin(), cameraAt(-0.64f, -4.f));
        Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
        ASSERT_NO_FATAL_FAILURE(scanFrom(pipeline, f, poses));
        const FrameResult result = pipeline.processFrame(f.frame(camera).view());
        EXPECT_EQ(result.fused, !both) << nameOf(result.status);
        EXPECT_EQ(result.relocalized, !both);
        if (!both) {
            EXPECT_LT(poseError(result.T_volume_camera, sameView).position, 5e-3);
        }
    }
}

// The same two places in different colors. If both are mapped, the camera is found at its own, although the first
// three alignments end at the other one: every pose has to be compared with the colors predicted for it. If only
// the other one is mapped, the frame is not fused, unless it has no colors to tell. A frame that is exposed for
// less than half as long gives the same results.
TEST(Relocalization, TellsPlacesOfTheSameShapeApartByTheirColors)
{
    const SceneFixture f = coloredGroupsFixture();
    const Eigen::Matrix4f camera = cameraAt(-0.75f, -4.f);
    const std::vector<Eigen::Matrix4f> otherPlace = {cameraAt(0.67f, -4.f), cameraAt(0.83f, -4.f),
                                                     cameraAt(0.75f, 20.f)};
    std::vector<Eigen::Matrix4f> bothPlaces = otherPlace;
    bothPlaces.insert(bothPlaces.begin(), cameraAt(-0.64f, -4.f));
    const SensorFrame frame = f.frame(camera);
    const SensorFrame dark{frame.depth, 0.4 * frame.bgr};
    const SensorFrame colorless{frame.depth, cv::Mat()};
    struct Case {
        const char* name;
        const std::vector<Eigen::Matrix4f>& mapped;
        const SensorFrame& frame;
        bool fused;
    };
    for (const Case& c :
         {Case{"both places", bothPlaces, frame, true}, Case{"both places, dark", bothPlaces, dark, true},
          Case{"both places, no colors", bothPlaces, colorless, false}, Case{"other place", otherPlace, frame, false},
          Case{"other place, dark", otherPlace, dark, false},
          Case{"other place, no colors", otherPlace, colorless, true}}) {
        SCOPED_TRACE(c.name);
        Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
        ASSERT_NO_FATAL_FAILURE(scanFrom(pipeline, f, c.mapped));
        const FrameResult result = pipeline.processFrame(c.frame.view());
        EXPECT_EQ(result.fused, c.fused) << nameOf(result.status);
        EXPECT_EQ(result.relocalized, c.fused);
        if (result.fused && &c.mapped == &bothPlaces) {
            EXPECT_LT(poseError(result.T_volume_camera, camera).position, 5e-3);
        }
    }
}

// During a dropout the camera moves 12 cm sideways in front of the default scene. The tracking reports Ok at a
// wrong pose, which only the comparison with the model after a failure reveals.
TEST(Relocalization, ChecksThePoseOfATrackedFrameAfterAFailure)
{
    SceneFixture f{.camera = synthetic::Intrinsics::tum().scaled(2)};
    const auto sideways = [](float x) { return synthetic::makePose(0.f, 0.f, Eigen::Vector3f(x, 0.f, -1.f)); };
    for (const bool relocalization : {false, true}) {
        SCOPED_TRACE(relocalization ? "with the relocalization" : "without the relocalization");
        f.settings.relocalization = relocalization;
        Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
        ASSERT_TRUE(pipeline.processFrame(f.frame(sideways(0.f)).view(), isometry(sideways(0.f))).fused);
        ASSERT_FALSE(pipeline.processFrame(emptyFrame(f).view()).fused);
        const FrameResult result = pipeline.processFrame(f.frame(sideways(0.12f)).view());
        const PoseError error = poseError(result.T_volume_camera, sideways(0.12f));
        std::cout << (relocalization ? "with: " : "without: ") << nameOf(result.status) << ", "
                  << (result.relocalized ? "relocalized, " : "") << error.position * 1e3 << " mm\n";
        if (relocalization)
            EXPECT_TRUE(!result.fused || error.position < 5e-3);
        else
            EXPECT_TRUE(result.fused && error.position > 0.05) << "the case does not test anything any more";
    }
}

// The tracking does not look at the colors, so after a failure the check of the pose has to
TEST(Relocalization, ChecksTheColorsOfATrackedFrameAfterAFailure)
{
    const SceneFixture f = coloredGroupsFixture();
    const SceneFixture swapped = coloredGroupsFixture(true);
    const Eigen::Matrix4f pose = cameraAt(0.75f, -4.f);
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    ASSERT_NO_FATAL_FAILURE(scanFrom(pipeline, f, {cameraAt(0.67f, -4.f), pose}));
    ASSERT_FALSE(pipeline.processFrame(emptyFrame(f).view()).fused);
    const FrameResult other = pipeline.processFrame(swapped.frame(pose).view());
    EXPECT_FALSE(other.fused);
    EXPECT_EQ(other.status, TrackingStatus::Implausible);
    const FrameResult same = pipeline.processFrame(f.frame(pose).view());
    EXPECT_TRUE(same.fused) << nameOf(same.status);
    EXPECT_FALSE(same.relocalized);
}

// The clutter scene with spots of different colors on the plane. They stand out from it by 1 cm, which the comparison
// of the depths tolerates.
SceneFixture spottedFixture()
{
    SceneFixture f = clutterFixture();
    const std::array<Eigen::Vector3f, 3> colors = {Eigen::Vector3f(0.1f, 0.1f, 0.1f), Eigen::Vector3f(0.9f, 0.9f, 0.9f),
                                                   Eigen::Vector3f(0.1f, 0.2f, 0.9f)};
    constexpr float kRadius = 0.125f;
    for (int row = 0; row < 5; ++row) {
        for (int column = 0; column < 8; ++column) {
            const float x = 0.28f * static_cast<float>(column) + 0.1f * static_cast<float>(row % 3) - 1.1f;
            const float y = 0.28f * static_cast<float>(row) - 0.56f;
            f.scene.spheres.push_back({Eigen::Vector3f(x, y, f.scene.planeZ - 0.01f + kRadius), kRadius,
                                       colors[static_cast<std::size_t>(row + column) % colors.size()]});
        }
    }
    return f;
}

// While the camera is tracked, it moves 12 cm sideways between two frames. The tracking reports Ok near the last pose,
// but with far fewer inliers than before. With and without colors the search finds the pose that explains the frame.
// With the colors of another scene, the frame is fused nowhere: they contradict at the tracked pose, too.
TEST(Relocalization, DoesNotFuseAtAWrongPoseThatIsTracked)
{
    SceneFixture f = spottedFixture();
    const Eigen::Matrix4f pose = cameraAt(0.08f, 8.f);
    struct Case {
        const char* name;
        bool relocalization;
        cv::Mat (*colorsOf)(const cv::Mat& bgr);
        bool fused;
    };
    const auto own = [](const cv::Mat& bgr) { return bgr; };
    const auto none = [](const cv::Mat&) { return cv::Mat(); };
    const auto inverted = [](const cv::Mat& bgr) -> cv::Mat { return 255 - bgr; };
    for (const Case& c :
         {Case{"without the relocalization", false, own, true}, Case{"own colors", true, own, true},
          Case{"no colors", true, none, true}, Case{"other colors", true, inverted, false}}) {
        SCOPED_TRACE(c.name);
        f.settings.relocalization = c.relocalization;
        Recording record(f);
        Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
        ASSERT_NO_FATAL_FAILURE(scan(pipeline, record));
        SensorFrame frame = record(pose);
        frame.bgr = c.colorsOf(frame.bgr);
        const FrameResult result = pipeline.processFrame(frame.view());
        const PoseError error = poseError(result.T_volume_camera, pose);
        std::cout << c.name << ": " << nameOf(result.status) << ", " << (result.relocalized ? "relocalized, " : "")
                  << error.position * 1e3 << " mm\n";
        EXPECT_EQ(result.fused, c.fused);
        EXPECT_EQ(result.relocalized, c.relocalization && c.fused);
        if (!c.relocalization)
            EXPECT_GT(error.position, 0.05) << "the case does not test anything any more";
        else if (c.fused)
            EXPECT_LT(error.position, 5e-3);
        else
            EXPECT_EQ(result.status, TrackingStatus::Implausible);
    }
}

// After a sphere was taken away, it stays in the model, so that some 6% of the pixels are behind the model at the right
// pose. That is no reason to refuse the pose unless the tracking has failed: then a frame that the volume does not
// show, or one that is tracked on from a slightly wrong pose, can look like that, too. After ten more frames it is no
// reason again.
TEST(Relocalization, AllowsForAnObjectThatWasTakenAwayUnlessTheTrackingHasFailed)
{
    struct Case {
        const char* name;
        int framesAfterFailure; // with the sphere, 0 without a failure
        bool jump;              // of the camera, the same as above
        bool colors;
        bool fused;
    };
    for (const Case& c : {Case{"the pose found replaces the tracked one", 10, true, false, true},
                          Case{"the colors refuse the tracked pose", 0, true, true, false},
                          Case{"tracked soon after a failure", 1, false, true, false}}) {
        SCOPED_TRACE(c.name);
        const SceneFixture f = spottedFixture();
        SceneFixture before = f;
        before.scene.spheres.push_back(
            {Eigen::Vector3f(0.1f, 0.f, 0.f), 0.15f, Eigen::Vector3f(0.2f, 0.9f, 0.3f)});
        Recording recordBefore(before);
        Recording record(f);
        Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
        ASSERT_NO_FATAL_FAILURE(scan(pipeline, recordBefore));
        const float x = c.jump ? 0.08f : 0.2f;
        if (c.framesAfterFailure > 0) {
            ASSERT_FALSE(pipeline.processFrame(emptyFrame(f).view()).fused);
        }
        for (int i = 0; i < c.framesAfterFailure; ++i)
            ASSERT_TRUE(pipeline.processFrame(recordBefore(cameraAt(0.2f, 8.f)).view()).fused);
        for (int i = 0; i < 5; ++i) {
            const Eigen::Matrix4f pose = cameraAt(x - 0.002f * static_cast<float>(i), 8.f);
            SensorFrame frame = record(pose);
            if (!c.colors)
                frame.bgr = cv::Mat();
            const FrameResult result = pipeline.processFrame(frame.view());
            EXPECT_EQ(result.fused, c.fused) << "frame " << i << ": " << nameOf(result.status);
            EXPECT_EQ(result.relocalized, c.fused && i == 0);
            if (c.fused) {
                EXPECT_LT(poseError(result.T_volume_camera, pose).position, 5e-3) << "frame " << i;
                EXPECT_GT(result.timings.relocalization, 0.) << "the pose of frame " << i << " is not checked";
            }
        }
    }
}

// White bars come into view that cover half of it, or a large part of the scene is taken away. Both leave a tracked
// frame with far fewer inliers than those before it. But the rest of the frame has the colors of the model, and what
// does not agree is all in front of the model or all behind it, so no other pose is searched for: the results are those
// of a pipeline without the relocalization, bit for bit.
TEST(Relocalization, KeepsATrackedPoseWhenTheSceneChanges)
{
    for (const bool added : {true, false}) {
        SCOPED_TRACE(added ? "added" : "taken away");
        SceneFixture f = clutterFixture();
        SceneFixture before = f;
        if (!added)
            before.scene.spheres.push_back(
                {Eigen::Vector3f(0.1f, 0.f, -0.3f), 0.25f, Eigen::Vector3f(0.2f, 0.9f, 0.3f)});
        Recording record(before);
        Pipeline with = makePipeline(f.intrinsics, f.settings);
        f.settings.relocalization = false;
        Pipeline without = makePipeline(f.intrinsics, f.settings);
        ASSERT_NO_FATAL_FAILURE(scan(with, record));
        Recording same(before);
        ASSERT_NO_FATAL_FAILURE(scan(without, same));
        SensorFrame frame = noisyFrame(f, cameraAt(0.2f, 8.f), 100);
        if (added) {
            const int width = frame.depth.cols / 8;
            for (int u = 0; u < frame.depth.cols; u += 2 * width) {
                frame.depth.colRange(u, u + width).setTo(static_cast<std::uint16_t>(0.5f * kDepthScale));
                frame.bgr.colRange(u, u + width).setTo(cv::Scalar::all(255));
            }
        }
        const FrameResult result = with.processFrame(frame.view());
        EXPECT_TRUE(result.fused) << nameOf(result.status);
        EXPECT_FALSE(result.relocalized);
        EXPECT_GT(result.timings.relocalization, 0.) << "the frame is not suspicious";
        EXPECT_TRUE(sameResult(result, without.processFrame(frame.view())));
        expectSameState(with, stateOf(without));
    }
}

// After a failure, the poses of ten tracked frames are checked, and that of the eleventh is not
TEST(Relocalization, ChecksThePosesOfTheFramesAfterAFailure)
{
    const SceneFixture f = clutterFixture();
    Recording record(f);
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    ASSERT_NO_FATAL_FAILURE(scan(pipeline, record));
    ASSERT_FALSE(pipeline.processFrame(emptyFrame(f).view()).fused);
    for (int i = 1; i <= 11; ++i) {
        const FrameResult result = pipeline.processFrame(record(cameraAt(0.2f, 8.f)).view());
        EXPECT_TRUE(result.fused) << "frame " << i << ": " << nameOf(result.status);
        EXPECT_EQ(result.timings.relocalization > 0., i <= 10) << "frame " << i;
    }
}

// A run without a failure, and one in which the tracking recovers by itself after dropouts, are the same
// with and without the relocalization, bit for bit
TEST(Relocalization, DoesNotChangeARunThatDoesNotNeedIt)
{
    SceneFixture f = clutterFixture();
    Recording record(f);
    Pipeline with = makePipeline(f.intrinsics, f.settings);
    f.settings.relocalization = false;
    Pipeline without = makePipeline(f.intrinsics, f.settings);
    for (int i = 0; i < 8; ++i) {
        const bool dropout = i == 3 || i == 5 || i == 6;
        const SensorFrame frame = dropout ? emptyFrame(f) : record(cameraAt(0.01f * static_cast<float>(i), 0.f));
        const FrameResult result = with.processFrame(frame.view());
        EXPECT_EQ(result.fused, !dropout) << "frame " << i << ": " << nameOf(result.status);
        EXPECT_FALSE(result.relocalized) << "frame " << i;
        EXPECT_TRUE(sameResult(result, without.processFrame(frame.view()))) << "frame " << i;
    }
    expectSameState(with, stateOf(without));
}

// The search starts only in a placement that is confirmed: before, the failure of a complete frame discards
// it
TEST(Relocalization, SearchesOnlyAConfirmedPlacement)
{
    const SceneFixture f = clutterFixture();
    Recording record(f);
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    ASSERT_TRUE(pipeline.processFrame(record(cameraAt(0.f, 0.f)).view()).fused);
    ASSERT_EQ(pipeline.placement(), VolumePlacement::Provisional);
    const FrameResult failed = pipeline.processFrame(record(cameraAt(0.f, 20.f)).view());
    EXPECT_FALSE(failed.fused);
    EXPECT_EQ(failed.timings.relocalization, 0.);
    ASSERT_EQ(pipeline.placement(), VolumePlacement::None);

    // The same frames as for a pipeline that starts with them, which has to find a lost camera alike
    Pipeline reference = makePipeline(f.intrinsics, f.settings);
    for (const Eigen::Matrix4f& pose : {cameraAt(0.f, 0.f), cameraAt(0.02f, 2.f), cameraAt(0.02f, 22.f)}) {
        const SensorFrame frame = record(pose);
        const FrameResult result = pipeline.processFrame(frame.view());
        EXPECT_TRUE(result.fused) << nameOf(result.status);
        EXPECT_TRUE(sameResult(result, reference.processFrame(frame.view())));
    }
    expectSameState(pipeline, stateOf(reference));
}

// With constant velocity, the frame after a relocalization is tracked from no motion: the last motion of
// the ICP is the correction of the pose found
TEST(Relocalization, StartsFromNoMotionWithConstantVelocity)
{
    SceneFixture f = clutterFixture();
    f.settings.constantVelocity = true;
    Recording record(f);
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    ASSERT_NO_FATAL_FAILURE(scan(pipeline, record));
    const Eigen::Matrix4f pose = cameraAt(0.2f, -12.f);
    const FrameResult found = pipeline.processFrame(record(pose).view());
    ASSERT_TRUE(found.relocalized) << nameOf(found.status);

    // The same model prediction, tracked from no motion by an ICP of the test
    const SensorFrame frame = record(pose);
    InputFrame input = makeInputFrame(f.intrinsics, f.settings.depthRange);
    Preprocessing preprocessing = makePreprocessing(f.intrinsics);
    input.upload(frame.view());
    VertexNormalPyramid current(testContext(), f.intrinsics);
    preprocessing.computeCurrent(input.depth(), current);
    const SurfaceMaps prediction = pipeline.model();
    VertexNormalPyramid model(testContext(), f.intrinsics, prediction.vertices, prediction.normals);
    preprocessing.computeModel(model);
    Icp icp(testContext(), testQueue(), openclEnvironment().programs.icp, f.intrinsics, f.settings.icp);
    const IcpResult expected = icp.track(current, model, Eigen::Isometry3d::Identity());

    const FrameResult next = pipeline.processFrame(frame.view());
    ASSERT_TRUE(next.icp.has_value());
    EXPECT_TRUE(sameStatistics(*next.icp, expected.statistics));
}

} // namespace kinfu::test
