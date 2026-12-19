#pragma once

#include <cstddef>
#include <limits>
#include <vector>

#include <Eigen/Core>

namespace kinfu::test {

// Host copy of the vertex and normal maps of one pyramid level, planar as on the device
// (VertexNormalPyramid). Pixels are addressed by their row-major index.
struct HostMaps {
    int width = 0;
    int height = 0;
    std::vector<float> vertices;
    std::vector<float> normals;

    HostMaps() = default;
    // All entries invalid (NaN).
    HostMaps(int w, int h)
        : width(w), height(h), vertices(3 * pixels(), std::numeric_limits<float>::quiet_NaN()),
          normals(3 * pixels(), std::numeric_limits<float>::quiet_NaN())
    {
    }

    [[nodiscard]] std::size_t pixels() const
    {
        return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    }
    [[nodiscard]] Eigen::Vector3f vertex(std::size_t i) const { return get(vertices, i); }
    [[nodiscard]] Eigen::Vector3f normal(std::size_t i) const { return get(normals, i); }
    void setVertex(std::size_t i, const Eigen::Vector3f& v) { set(vertices, i, v); }
    void setNormal(std::size_t i, const Eigen::Vector3f& n) { set(normals, i, n); }

private:
    [[nodiscard]] Eigen::Vector3f get(const std::vector<float>& map, std::size_t i) const
    {
        return {map[i], map[i + pixels()], map[i + 2 * pixels()]};
    }
    void set(std::vector<float>& map, std::size_t i, const Eigen::Vector3f& value) const
    {
        map[i] = value.x();
        map[i + pixels()] = value.y();
        map[i + 2 * pixels()] = value.z();
    }
};

} // namespace kinfu::test
