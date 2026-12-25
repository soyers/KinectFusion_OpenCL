#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include <CL/opencl.hpp>
#include <Eigen/Geometry>

#include "kinfu/icp.hpp"
#include "kinfu/intrinsics.hpp"
#include "kinfu/preprocessing.hpp"
#include "kinfu/raycaster.hpp"
#include "kinfu/tsdf_volume.hpp"
#include "kinfu/vertex_normal_pyramid.hpp"

#include "viewpoints.hpp"

namespace kinfu {

// A frame whose camera is checked or searched, apart from its maps
struct QueryFrame {
    std::span<const std::uint8_t> bgr; // its colors as in DepthFrameView, empty without colors
    // Whether the tracking has failed, that of this frame or of one before it since which the tracked poses are not
    // trusted again. The camera can be anywhere then, or be tracked on from a pose that is slightly wrong. Otherwise it
    // sees the volume, and something that the model shows there can have been taken away.
    bool afterFailure;
};

// Finds the camera of a frame in the volume when its motion is unknown, because the tracking has failed.
//
// The search starts from the places where the camera has been (Viewpoints), and from the last one turned
// about its axes, for a camera that turned too fast to be tracked. It predicts a small depth image of the
// volume for each of them, once for all frames of a loss, during which the volume does not change. For a
// frame it aligns the frame with the model from the few views most similar to it, first with wide gates,
// then with narrow ones, and keeps the pose that explains most of the frame.
//
// A frame fused at a wrong pose corrupts the model for good, a frame that is not found only delays the
// scan. So a pose is only accepted if the model there agrees with the frame and the frame determines the
// pose, and none is if the model agrees at different poses, whether the frame determines them or can slide along
// the model there. To notice a second place of the same shape, one alignment starts at another place than the
// others. Places of the same shape are told apart by their colors: the model does not agree where they contradict
// those of the frame. Where they have too little contrast to tell, the depth decides alone.
//
// The tracking can also end at a wrong pose and report Ok. Then it usually explains the frame much worse than those
// before it, but so it does when something moves into view or is taken away. The colors can tell the two apart: they
// are compared only where the depths agree, which leaves out most of what has moved. Where they do not contradict, but
// the model does not agree with the frame, the pose is compared with one that the search finds: a wrong pose is
// replaced by one that explains clearly more of the frame.
//
// Works on the coarsest level of the pyramid of the frame that is detailed enough and owns the components
// and maps for images of that size, so it changes neither the volume nor the maps of the caller. The same
// calls find the same poses. Not thread-safe.
class Relocalizer {
public:
    // The programs are those of the components, built for the device of queue. current is the pyramid that
    // holds the vertex and normal maps of the frame when one of the functions below that judge a frame is
    // called, whose maps are shared, for images of the size of intrinsics. Throws like the constructors of
    // the components.
    Relocalizer(const cl::Context& context, const cl::CommandQueue& queue, const cl::Program& preprocessing,
                const cl::Program& icp, const cl::Program& raycaster, const Intrinsics& intrinsics,
                const VertexNormalPyramid& current);

    // To be called when a frame was fused into the volume at the rigid pose T_volume_camera, with the
    // statistics of its tracking if it was tracked
    void frameFused(const Eigen::Isometry3d& T_volume_camera, const std::optional<IcpStatistics>& tracking);
    // To be called when the volume was cleared: forgets where the camera was
    void volumeCleared();

    // Whether the frame can be fused at the pose T_volume_camera that it was tracked to from the last one: the
    // model there agrees with it, and it determines the pose, not much worse than the last tracked frame
    [[nodiscard]] bool trusts(const TsdfVolume& volume, const QueryFrame& frame,
                              const Eigen::Isometry3d& T_volume_camera, const IcpStatistics& tracking);
    // Whether the tracking of a frame, whose result is Ok, went so much worse than that of the frames fused before it
    // that its pose may be wrong. Needs no work of the device.
    [[nodiscard]] bool isSuspicious(const IcpStatistics& tracking) const;
    // Whether the colors of the frame contradict those of the model at the pose T_volume_camera
    [[nodiscard]] bool colorsContradict(const TsdfVolume& volume, std::span<const std::uint8_t> bgr,
                                        const Eigen::Isometry3d& T_volume_camera);
    // The pose T_volume_camera of the camera of the frame, accurate enough for the tracking to start from
    // it, or nothing if it is not found. volume is unchanged since the last call of frameFused.
    // T_volume_refused: the pose that the frame was tracked to, if that was refused. If the model agrees with
    // the frame there, the camera can still be there, so it is not found at another place.
    [[nodiscard]] std::optional<Eigen::Isometry3d> find(const TsdfVolume& volume, const QueryFrame& frame,
                                                        const std::optional<Eigen::Isometry3d>& T_volume_refused);
    // The same for a frame that was tracked to T_volume_camera, where its colors do not contradict, if the model at the
    // pose found agrees with clearly more of the frame. Nothing if the model also agrees with the frame at
    // T_volume_camera, or if nearly nothing of the frame is behind the model there or nearly nothing in front of it:
    // then the scene can have changed, or too little of the model is in view to tell.
    [[nodiscard]] std::optional<Eigen::Isometry3d> findBetter(const TsdfVolume& volume,
                                                              const QueryFrame& frame,
                                                              const Eigen::Isometry3d& T_volume_camera);
    // Whether tracked, the result Ok of the tracking of the frame against the model predicted from the pose
    // that find or findBetter returned, is still that pose, the model still agrees with the frame there,
    // and the frame determines it
    [[nodiscard]] bool confirms(const TsdfVolume& volume, const QueryFrame& frame,
                                const Eigen::Isometry3d& T_volume_found, const IcpResult& tracked);

private:
    // What a camera at a pose sees of the volume
    struct View {
        Eigen::Isometry3d T_volume_camera;
        std::vector<float> depth; // of the size of viewIntrinsics_
    };
    // An alignment of the frame with the model: the pose reached so far, and the last step to it
    struct Alignment {
        Eigen::Isometry3d T_volume_camera;
        IcpResult lastStep;
    };
    // How well the tracking of a frame ended
    struct TrackingQuality {
        double inlierRatio; // of the points of the frame
        double rmse;        // IcpStatistics::rmse
    };
    // A pose that the camera of the frame may have
    struct Candidate {
        Eigen::Isometry3d T_volume_camera;
        bool determined; // whether the frame determines it, as far as that has been checked
        std::int64_t agreeing = 0; // the number of pixels whose depths agree with the model, once compared
    };

    Relocalizer(const cl::Context& context, const cl::CommandQueue& queue, const cl::Program& preprocessing,
                const cl::Program& icp, const cl::Program& raycaster, const Intrinsics& intrinsics, int level,
                const VertexNormalPyramid& current);

    // The pose that the search finds for the frame with the depth measured
    [[nodiscard]] std::optional<Candidate> search(const TsdfVolume& volume, const std::vector<float>& measured,
                                                  const QueryFrame& frame);
    void renderViews(const TsdfVolume& volume);
    // The poses to align the frame from: of the views most similar to it, and of the most similar one at
    // another place
    [[nodiscard]] std::vector<Eigen::Isometry3d> startsFor(const std::vector<float>& measured) const;
    // The poses at which the alignments from starts have settled, determined or not by their normal equations
    [[nodiscard]] std::vector<Candidate> alignFrom(const TsdfVolume& volume,
                                                   const std::vector<Eigen::Isometry3d>& starts);
    // One more step of the alignments, each with the model predicted from the pose it has reached. Drops
    // those that fail.
    void align(Icp& icp, const TsdfVolume& volume, std::vector<Alignment>& alignments);
    // Whether the model agrees with the frame at the pose and the frame determines it
    [[nodiscard]] bool accepts(const TsdfVolume& volume, const QueryFrame& frame,
                               const Eigen::Isometry3d& T_volume_camera);
    // Those of the candidates, which are not more than the frame is aligned from, at which the model agrees with the
    // frame: the depth that the volume shows a camera there does, and the colors do not contradict those of the
    // frame. They stay determined only if the frame cannot slide along the model there.
    [[nodiscard]] std::vector<Candidate> agreeingAmong(const std::vector<Candidate>& candidates,
                                                       const TsdfVolume& volume, const std::vector<float>& measured,
                                                       const QueryFrame& frame);
    // Whether the frame determines the pose for which an image of raycaster_ was predicted: it cannot slide there
    // along the model
    [[nodiscard]] bool determinesPose(int image) const;
    // The depths that the volume shows a camera at each of the poses, one image after the other. The host waits
    // for the device once, not for every image.
    [[nodiscard]] std::vector<float> predictedDepths(Raycaster& raycaster, const TsdfVolume& volume,
                                                     const std::vector<Eigen::Isometry3d>& poses);
    // The depth of the frame
    [[nodiscard]] std::vector<float> measuredDepth() const;

    cl::CommandQueue queue_;
    Intrinsics frameIntrinsics_;
    int level_;             // of the pyramid of the frame
    Intrinsics intrinsics_; // of the images that are aligned, those of that level
    Intrinsics viewIntrinsics_;
    Preprocessing preprocessing_;
    Raycaster raycaster_;
    Raycaster viewRaycaster_;
    VertexNormalPyramid current_; // level 0 is a level of the pyramid of the caller
    VertexNormalPyramid model_;   // level 0 are the maps of raycaster_
    Icp wideIcp_;
    Icp narrowIcp_;
    Viewpoints viewpoints_;
    std::optional<Eigen::Isometry3d> lastPose_; // of the last fused frame
    std::vector<View> views_;                   // of the volume since then, empty until find needs them
    // IcpStatistics::minEigenvalueRatio of the last frame that was tracked, empty before the first one
    std::optional<double> lastEigenvalueRatio_;
    // Moving mean over the frames that were tracked and fused, which starts with the first of them. Empty before it.
    std::optional<TrackingQuality> usualQuality_;
};

} // namespace kinfu
