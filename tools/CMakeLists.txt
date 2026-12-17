# Trajectory evaluation. It only depends on Eigen, not on the reconstruction code.
add_library(kinfu_trajectory_evaluation STATIC trajectory_evaluation.cpp)
target_include_directories(kinfu_trajectory_evaluation PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(kinfu_trajectory_evaluation PUBLIC Eigen3::Eigen)

add_executable(kinfu_evaluate_trajectory evaluate_trajectory.cpp)
target_link_libraries(kinfu_evaluate_trajectory PRIVATE kinfu_trajectory_evaluation)
