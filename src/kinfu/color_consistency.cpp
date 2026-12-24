#include "color_consistency.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <Eigen/Geometry>

#include "camera.hpp"
#include "depth_consistency.hpp"

namespace kinfu {
namespace {

// The width of a cell in pixels of the pyramid level
constexpr int kCell = 4;
// The surroundings of a cell reach this number of cells to each side, a tenth of the width of an image of 160
// pixels: the difference between a bright and a dark object counts, that between two sides of a room does not
constexpr int kSurroundings = 4;
// The least standard deviation of what is compared, that of ten steps of an 8-bit image
constexpr double kMinContrast = 0.04;

// The colors of a cell in the frame and in the model, a column (red, green, blue, 1) for each, or zero without one
using Cell = Eigen::Matrix<float, 4, 2>;

} // namespace

std::optional<double> correlateColors(std::span<const std::uint8_t> bgr, const Intrinsics& intrinsics, int level,
                                      std::span<const float> measuredDepth, std::span<const float> predictedDepth,
                                      std::span<const float> predictedColors, Surroundings surroundings)
{
    const Intrinsics image = intrinsics.level(level);
    const std::size_t pixels = pixelCount(image);
    if ((!bgr.empty() && bgr.size() != 3 * pixelCount(intrinsics)) || measuredDepth.size() != pixels ||
        predictedDepth.size() != pixels || predictedColors.size() != 3 * pixels)
        throw std::invalid_argument("correlateColors: the images must have the size of the frame or of its level");
    if (bgr.empty())
        return std::nullopt;

    const int columns = image.width / kCell;
    const int rows = image.height / kCell;
    const auto index = [](int u, int v, int width) { return static_cast<std::size_t>(v * width + u); };
    std::vector<Cell> cells;
    std::vector<bool> compared; // the cells with a color of the model, in the middle of which the depths agree
    for (int v = 0; v < rows; ++v) {
        for (int u = 0; u < columns; ++u) {
            Cell cell = Cell::Zero();
            // The mean of the pixels of the frame at the places of those of the level (see Intrinsics::level)
            for (int y = v * kCell; y < (v + 1) * kCell; ++y) {
                for (int x = u * kCell; x < (u + 1) * kCell; ++x) {
                    const std::size_t i = 3 * index(x << level, y << level, intrinsics.width);
                    cell.col(0) += Eigen::Vector4f(bgr[i + 2], bgr[i + 1], bgr[i], 255.f) / (255.f * kCell * kCell);
                }
            }
            // The model is smooth, so its color in the middle of the cell is enough
            const std::size_t i = index(u * kCell + kCell / 2, v * kCell + kCell / 2, image.width);
            const Eigen::Vector4f color(predictedColors[i], predictedColors[pixels + i],
                                        predictedColors[2 * pixels + i], 1.f);
            // Black is also what the model shows of a surface that only frames without colors have seen
            const bool hasColor = !std::isnan(predictedDepth[i]) && color != Eigen::Vector4f::UnitW();
            if (hasColor)
                cell.col(1) = color;
            cells.push_back(cell);
            compared.push_back(hasColor && depthsAgree(measuredDepth[i], predictedDepth[i]));
        }
    }

    // The differences from the mean of the surroundings, undefined where these contain no cell with a color. With
    // Surroundings::Compared, the compared cells are looked up as in an image that is shifted by (du, dv) cells.
    using Details = std::vector<Eigen::Matrix<float, 3, 2>>;
    const auto counts = [&](int u, int v) {
        return surroundings == Surroundings::All ||
               (u >= 0 && u < columns && v >= 0 && v < rows && compared[index(u, v, columns)]);
    };
    const auto detailsShifted = [&](int du, int dv) {
        Details result;
        for (int v = 0; v < rows; ++v) {
            for (int u = 0; u < columns; ++u) {
                Cell sum = Cell::Zero();
                for (int y = std::max(v - kSurroundings, 0); y <= std::min(v + kSurroundings, rows - 1); ++y) {
                    for (int x = std::max(u - kSurroundings, 0); x <= std::min(u + kSurroundings, columns - 1); ++x) {
                        if (counts(x - du, y - dv))
                            sum += cells[index(x, y, columns)];
                    }
                }
                result.push_back(cells[index(u, v, columns)].topRows<3>() - sum.colwise().hnormalized());
            }
        }
        return result;
    };
    const Details details = detailsShifted(0, 0);

    // The sums over the compared cells, with the frame shifted by (du, dv) cells
    struct Sums {
        double frame = 0.;
        double model = 0.;
        double product = 0.;
        int cells = 0;
    };
    const auto compare = [&](int du, int dv) {
        const Details shifted = surroundings == Surroundings::All ? details : detailsShifted(du, dv);
        Sums sums;
        // The same cells for every shift, so without those at the border
        for (int v = 1; v < rows - 1; ++v) {
            for (int u = 1; u < columns - 1; ++u) {
                const std::size_t i = index(u, v, columns);
                if (!compared[i])
                    continue;
                const auto frame = shifted[index(u + du, v + dv, columns)].col(0);
                const auto model = details[i].col(1);
                sums.frame += double{frame.squaredNorm()};
                sums.model += double{model.squaredNorm()};
                sums.product += double{frame.dot(model)};
                ++sums.cells;
            }
        }
        return sums;
    };

    // Too little contrast in the three channels together, or no cell. Tested for every shift, it could leave out the
    // right one only, and the best of the others would say nothing.
    const Sums unshifted = compare(0, 0);
    if (std::min(unshifted.frame, unshifted.model) <= 3. * unshifted.cells * kMinContrast * kMinContrast)
        return std::nullopt;
    double best = -1.;
    for (int dv = -1; dv <= 1; ++dv) {
        for (int du = -1; du <= 1; ++du) {
            const Sums sums = compare(du, dv);
            best = std::max(best, sums.product / std::sqrt(sums.frame * sums.model));
        }
    }
    return best;
}

} // namespace kinfu
