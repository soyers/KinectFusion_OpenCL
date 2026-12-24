// Tests of what the relocalizer asks of a pose, called directly: in the pipeline a pose that one of its conditions
// refuses is mostly refused by another one as well.
#include <cstdint>
#include <optional>
#include <span>

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "kinfu/pose.hpp"
#include "kinfu/vertex_normal_pyramid.hpp"
#include "pipeline_fixture.hpp"
#include "relocalization_scenes.hpp"
#include "relocalizer.hpp"
#include "synthetic_scene.hpp"
#include "test_common.hpp"

namespace kinfu::test {
namespace {

// The statistics of a tracking whose normal equations have that ratio
IcpStatistics statistics(double minEigenvalueRatio)
{
    IcpStatistics result;
    result.minEigenvalueRatio = minEigenvalueRatio;
    return result;
}

IcpResult trackedBy(const Eigen::Vector3d& translation, double minEigenvalueRatio)
{
    Eigen::Isometry3d motion = Eigen::Isometry3d::Identity();
    motion.translation() = translation;
    return {TrackingStatus::Ok, motion, statistics(minEigenvalueRatio)};
}

// A relocalizer with the volume of a scene and the frame that it judges
class Judge {
public:
    explicit Judge(const SceneFixture& f)
        : fixture_(f),
          pipeline_(makePipeline(f.intrinsics, f.settings)),
          input_(makeInputFrame(f.intrinsics, f.settings.depthRange)),
          preprocessing_(makePreprocessing(f.intrinsics)),
          current_(testContext(), f.intrinsics),
          relocalizer_(testContext(), testQueue(), openclEnvironment().programs.preprocessing,
                       openclEnvironment().programs.icp, openclEnvironment().programs.raycaster, f.intrinsics, current_)
    {
    }

    void fuse(const Eigen::Matrix4f& pose)
    {
        ASSERT_TRUE(pipeline_.processFrame(noisyFrame(fixture_, pose, seed_++).view(), isometry(pose)).fused);
        relocalizer_.frameFused(isometry(pose), std::nullopt);
    }

    // The frame that the functions below judge, see QueryFrame
    void setFrame(const SensorFrame& frame, bool afterFailure = true)
    {
        frame_ = frame;
        afterFailure_ = afterFailure;
        input_.upload(frame_.view());
        preprocessing_.computeCurrent(input_.depth(), current_);
    }

    [[nodiscard]] bool trusts(const Eigen::Matrix4f& pose, double ratio)
    {
        return relocalizer_.trusts(pipeline_.volume(), query(), isometry(pose), statistics(ratio));
    }
    [[nodiscard]] bool confirms(const Eigen::Matrix4f& found, const IcpResult& tracked)
    {
        return relocalizer_.confirms(pipeline_.volume(), query(), isometry(found), tracked);
    }
    [[nodiscard]] std::optional<Eigen::Isometry3d> find(const std::optional<Eigen::Isometry3d>& refused = {})
    {
        return relocalizer_.find(pipeline_.volume(), query(), refused);
    }
    [[nodiscard]] std::optional<Eigen::Isometry3d> findBetter(const Eigen::Matrix4f& tracked)
    {
        return relocalizer_.findBetter(pipeline_.volume(), query(), isometry(tracked));
    }

    Relocalizer& relocalizer() { return relocalizer_; }

private:
    [[nodiscard]] QueryFrame query() const { return {frame_.view().bgr, afterFailure_}; }

    SceneFixture fixture_;
    Pipeline pipeline_;
    InputFrame input_;
    Preprocessing preprocessing_;
    VertexNormalPyramid current_;
    Relocalizer relocalizer_;
    SensorFrame frame_;
    bool afterFailure_ = true;
    std::uint32_t seed_ = 1;
};

} // namespace

// The right pose in a scene that determines it, with statistics of the tracking and colors that do or do not
TEST(Relocalizer, TrustsAndConfirmsOnlyWhatMeetsEveryCondition)
{
    const SceneFixture f = clutterFixture();
    const Eigen::Matrix4f pose = cameraAt(0.05f, 0.f);
    Judge judge(f);
    for (const float x : {-0.1f, 0.f, 0.1f})
        ASSERT_NO_FATAL_FAILURE(judge.fuse(cameraAt(x, 0.f)));
    const SensorFrame frame = noisyFrame(f, pose, 100);
    judge.setFrame(frame);
    const Eigen::Vector3d still = Eigen::Vector3d::Zero();

    EXPECT_TRUE(judge.trusts(pose, 2e-3));
    EXPECT_FALSE(judge.trusts(pose, 5e-4)) << "a small ratio";
    EXPECT_FALSE(judge.trusts(cameraAt(0.2f, 0.f), 2e-3)) << "another pose";
    EXPECT_TRUE(judge.confirms(pose, trackedBy(still, 2e-3)));
    EXPECT_FALSE(judge.confirms(pose, trackedBy(still, 5e-4))) << "a small ratio";
    // The pose reached is the right one, but it is not the one that was found
    EXPECT_FALSE(judge.confirms(cameraAt(-0.1f, 0.f), trackedBy({0.15, 0., 0.}, 2e-3))) << "far from the one found";

    // A scene that was tracked with a small ratio is tracked on, but the camera is not found in it
    judge.relocalizer().frameFused(isometry(cameraAt(0.1f, 0.f)), statistics(8e-4));
    EXPECT_TRUE(judge.trusts(pose, 5e-4));
    EXPECT_FALSE(judge.trusts(pose, 3e-4));
    EXPECT_FALSE(judge.confirms(pose, trackedBy(still, 5e-4)));

    // The same shape in other colors
    SceneFixture other = f;
    for (synthetic::Sphere& sphere : other.scene.spheres)
        sphere.colorBGR = Eigen::Vector3f::Ones() - sphere.colorBGR;
    other.scene.planeColorBGR = Eigen::Vector3f::Ones() - other.scene.planeColorBGR;
    judge.setFrame(noisyFrame(other, pose, 100));
    EXPECT_FALSE(judge.trusts(pose, 2e-3)) << "other colors";
    EXPECT_FALSE(judge.confirms(pose, trackedBy(still, 2e-3))) << "other colors";
    judge.setFrame({frame.depth, cv::Mat()});
    EXPECT_TRUE(judge.trusts(pose, 2e-3)) << "no colors";

    // A bare part of the plane, along which the frame can slide, whatever the ratio
    SceneFixture bare = f;
    bare.scene.spheres.clear();
    Judge plane(bare);
    ASSERT_NO_FATAL_FAILURE(plane.fuse(pose));
    plane.setFrame(noisyFrame(bare, pose, 100));
    EXPECT_FALSE(plane.trusts(pose, 2e-3)) << "a plane";
    EXPECT_FALSE(plane.confirms(pose, trackedBy(still, 2e-3))) << "a plane";
}

// The default scene determines the pose too badly for the normal equations of an alignment, although a camera that
// did not get lost is tracked in it
TEST(Relocalizer, FindsNothingWithASmallEigenvalueRatio)
{
    const SceneFixture f{.camera = synthetic::Intrinsics::tum().scaled(2)};
    Judge judge(f);
    for (const Eigen::Matrix4f& pose : synthetic::trajectory(21))
        ASSERT_NO_FATAL_FAILURE(judge.fuse(pose));
    judge.setFrame(noisyFrame(f, synthetic::trajectory(21)[10], 100));
    EXPECT_FALSE(judge.find());
}

// The pose that the frame was tracked to and that was refused matters only if it is another answer
TEST(Relocalizer, FindsTheCameraIfTheRefusedPoseIsNoOtherAnswer)
{
    const SceneFixture f = clutterFixture();
    const Eigen::Matrix4f pose = cameraAt(0.05f, 0.f);
    Judge judge(f);
    for (const float x : {-0.1f, 0.f, 0.1f})
        ASSERT_NO_FATAL_FAILURE(judge.fuse(cameraAt(x, 0.f)));
    judge.setFrame(noisyFrame(f, pose, 100));
    // Nothing, the same pose, and one at which the model does not agree
    for (const std::optional<Eigen::Isometry3d>& refused :
         {std::optional<Eigen::Isometry3d>(), std::optional(isometry(pose)),
          std::optional(isometry(cameraAt(0.2f, 0.f)))}) {
        const std::optional<Eigen::Isometry3d> found = judge.find(refused);
        ASSERT_TRUE(found);
        EXPECT_LT(poseError(*found, pose).position, 1e-2);
    }
}

// A group of spheres has moved along the edge between the wall and the floor. At its old place everything agrees with
// the model and the frame determines the pose. At the new one, if that has been mapped, everything but the spheres
// agrees. With few frames in the model its noise makes the ratio large there, with many the ratio is small. The
// camera can be there either way, so it is not found at the old place.
TEST(Relocalizer, FindsNothingIfTheModelAlsoAgreesWhereTheFrameCanSlide)
{
    SceneFixture f = groupsFixture({-0.75f});
    SceneFixture moved = groupsFixture({0.75f});
    f.scene.floorY = moved.scene.floorY = 0.5f;
    const Eigen::Matrix4f oldPlace = cameraAt(-0.75f, 0.f, -20.f);
    const Eigen::Matrix4f newPlace = cameraAt(0.75f, 0.f, -20.f);
    for (const int count : {1, 25}) {
        SCOPED_TRACE(count);
        Judge judge(f);
        for (int i = 0; i < count; ++i)
            ASSERT_NO_FATAL_FAILURE(judge.fuse(oldPlace));
        judge.setFrame(noisyFrame(moved, newPlace, 100));
        const std::optional<Eigen::Isometry3d> found = judge.find();
        ASSERT_TRUE(found);
        EXPECT_LT(poseError(*found, oldPlace).position, 1e-2);
        for (int i = 0; i < count; ++i)
            ASSERT_NO_FATAL_FAILURE(judge.fuse(newPlace));
        EXPECT_FALSE(judge.find());
    }
}

// A sphere was taken away, but the model still contains it: some 6% of the pixels are behind it at the right pose
TEST(Relocalizer, AllowsMoreBehindTheModelUnlessTheTrackingHasFailed)
{
    const SceneFixture f = clutterFixture();
    SceneFixture before = f;
    before.scene.spheres.push_back({Eigen::Vector3f(0.1f, 0.f, 0.f), 0.15f, Eigen::Vector3f(0.2f, 0.9f, 0.3f)});
    const Eigen::Matrix4f pose = cameraAt(0.05f, 0.f);
    Judge judge(before);
    for (const float x : {-0.1f, 0.f, 0.1f})
        ASSERT_NO_FATAL_FAILURE(judge.fuse(cameraAt(x, 0.f)));
    for (const bool afterFailure : {false, true}) {
        SCOPED_TRACE(afterFailure);
        judge.setFrame(noisyFrame(f, pose, 100), afterFailure);
        EXPECT_NE(judge.trusts(pose, 2e-3), afterFailure);
        EXPECT_NE(judge.find().has_value(), afterFailure);
        EXPECT_NE(judge.confirms(pose, trackedBy(Eigen::Vector3d::Zero(), 2e-3)), afterFailure);
    }
}

// The usual ratio of inliers and the usual residual follow those of the tracked frames slowly
TEST(Relocalizer, SuspectsAFrameThatIsTrackedMuchWorseThanUsual)
{
    Judge judge(clutterFixture());
    Relocalizer& relocalizer = judge.relocalizer();
    const auto tracked = [](std::int64_t inliers, double rmse) {
        IcpStatistics result;
        result.inliers = inliers;
        result.validPoints = 100;
        result.rmse = rmse;
        return result;
    };
    const auto fuse = [&](int count, const IcpStatistics& tracking) {
        for (int i = 0; i < count; ++i)
            relocalizer.frameFused(Eigen::Isometry3d::Identity(), tracking);
    };
    EXPECT_FALSE(relocalizer.isSuspicious(tracked(50, 1e-3))) << "nothing is usual yet";
    fuse(1, tracked(80, 1e-3));
    EXPECT_FALSE(relocalizer.isSuspicious(tracked(65, 1.8e-3)));
    EXPECT_TRUE(relocalizer.isSuspicious(tracked(55, 1e-3)));
    EXPECT_TRUE(relocalizer.isSuspicious(tracked(80, 2.2e-3)));

    fuse(5, tracked(50, 3e-3));
    EXPECT_TRUE(relocalizer.isSuspicious(tracked(50, 1e-3)));
    EXPECT_TRUE(relocalizer.isSuspicious(tracked(80, 3e-3)));
    fuse(20, tracked(50, 3e-3));
    EXPECT_FALSE(relocalizer.isSuspicious(tracked(50, 3e-3)));

    relocalizer.volumeCleared();
    EXPECT_FALSE(relocalizer.isSuspicious(tracked(10, 1e-2)));
}

// The tracking ended at a wrong pose. At 5 cm from the right one the model still agrees with some 86% of the frame,
// more than the 80% that it takes to agree, so the pose stays. At 10 cm it agrees with 70%, and the search finds the
// right pose.
TEST(Relocalizer, KeepsATrackedPoseWhereTheModelAgrees)
{
    const SceneFixture f = clutterFixture();
    const Eigen::Matrix4f pose = cameraAt(0.f, 0.f);
    Judge judge(f);
    for (const float x : {-0.1f, 0.f, 0.1f})
        ASSERT_NO_FATAL_FAILURE(judge.fuse(cameraAt(x, 0.f)));
    judge.setFrame(noisyFrame(f, pose, 100), false);
    EXPECT_FALSE(judge.findBetter(cameraAt(0.05f, 0.f)));
    const std::optional<Eigen::Isometry3d> found = judge.findBetter(cameraAt(0.1f, 0.f));
    ASSERT_TRUE(found);
    EXPECT_LT(poseError(*found, pose).position, 1e-2);
}

// An object was moved, so that the model agrees with only some 82% of the frame at the right pose
TEST(Relocalizer, ReplacesATrackedPoseOnlyByAClearlyBetterOne)
{
    const auto withSphereAt = [](float x) {
        SceneFixture f = clutterFixture();
        f.scene.spheres.push_back({Eigen::Vector3f(x, 0.f, -0.1f), 0.16f, Eigen::Vector3f::Constant(0.5f)});
        return f;
    };
    const Eigen::Matrix4f pose = cameraAt(0.f, 0.f);
    Judge judge(withSphereAt(-0.25f));
    for (const float x : {-0.1f, 0.f, 0.1f})
        ASSERT_NO_FATAL_FAILURE(judge.fuse(cameraAt(x, 0.f)));
    judge.setFrame(noisyFrame(withSphereAt(0.25f), pose, 100), false);
    const std::optional<Eigen::Isometry3d> found = judge.findBetter(cameraAt(0.06f, 0.f));
    ASSERT_TRUE(found);
    EXPECT_LT(poseError(*found, pose).position, 1e-2);
    EXPECT_FALSE(judge.findBetter(cameraAt(0.03f, 0.f))) << "the right pose agrees with 1.05 times the pixels only";
    EXPECT_FALSE(judge.findBetter(pose));
}

// The camera is still at one of two places of the same shape, but a sphere there has changed since the model was
// mapped, so that the model agrees with at least 1.1 times the pixels at the other place
TEST(Relocalizer, DoesNotTakeAChangeOfTheSceneForAWrongPose)
{
    const float tracked = -0.75f;
    const float other = 0.75f;
    struct Case {
        const char* name;
        std::optional<float> before; // x of the sphere from the place of the camera on, in the model
        std::optional<float> now;    // the same in the frame, and at the other place in the model
        float radius;
        bool found; // whether the camera is found at the other place
    };
    for (const Case& c : {Case{"taken away", -0.15f, std::nullopt, 0.2f, false},
                          Case{"added", std::nullopt, 0.15f, 0.2f, false},
                          // Nothing tells such a place from the right pose of a camera that was tracked to a wrong one
                          Case{"moved", -0.15f, 0.15f, 0.15f, true}}) {
        SCOPED_TRACE(c.name);
        SceneFixture f = groupsFixture({tracked, other});
        const auto put = [&](SceneFixture& scene, float place, const std::optional<float>& x) {
            if (x)
                scene.scene.spheres.push_back(
                    {Eigen::Vector3f(place + *x, 0.f, -0.2f), c.radius, Eigen::Vector3f::Constant(0.5f)});
        };
        put(f, other, c.now);
        SceneFixture before = f;
        put(before, tracked, c.before);
        put(f, tracked, c.now);
        Judge judge(before);
        ASSERT_NO_FATAL_FAILURE(judge.fuse(cameraAt(tracked, 0.f)));
        ASSERT_NO_FATAL_FAILURE(judge.fuse(cameraAt(other, 0.f)));
        judge.setFrame(noisyFrame(f, cameraAt(tracked, 0.f), 100), false);
        const std::optional<Eigen::Isometry3d> found = judge.findBetter(cameraAt(tracked, 0.f));
        EXPECT_EQ(found.has_value(), c.found);
        if (found) {
            EXPECT_LT(poseError(*found, cameraAt(other, 0.f)).position, 1e-2);
        }
    }
}

} // namespace kinfu::test
