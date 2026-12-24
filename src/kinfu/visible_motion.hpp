#pragma once

#include <span>

namespace kinfu {

// How well a surface determines the pose of the camera that sees it: the least share of the mean squared motion of its
// points that is along the normals, where the alignment sees it, over all small rigid motions of the surface. It is 0
// for a surface that can slide along itself, like a plane, an edge between two planes or a sphere, and does not depend
// on the size of the surface or its distance.
//
// The surface is given as measured by a camera and as predicted from the model for the same camera, as planar vertex
// and normal maps (see VertexNormalPyramid), NaN where there is none. The pixels count where both show the same
// surface. One normal of each product is measured and the other one predicted: their noise, which makes a plane look
// curved (IcpStatistics::minEigenvalueRatio), is independent and averages out, so that the result for a plane is about
// 0, of either sign. Normals that contradict each other, because the surfaces are not the same, lower it. It is 0 with
// too few such pixels. Throws std::invalid_argument if the maps differ in size or do not have three components.
[[nodiscard]] double leastVisibleMotion(std::span<const float> vertices, std::span<const float> normals,
                                        std::span<const float> modelVertices, std::span<const float> modelNormals);

} // namespace kinfu
