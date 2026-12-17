#include "param_provider.hpp"

#include <iostream>
#include <sstream>
#include <stdexcept>

namespace kinfu::app {

paramProvider::paramProvider(const int argc, const char * const argv[]) : desc("Options")
{
    // Declare the supported options
    desc.add_options()
        ("help,h",
            "Print help message")
        ("input,i", po::value<std::string>(&m_inputPath)->default_value("data/rgbd_dataset_freiburg1_xyz"),
            "Input directory")
        ("filename,f", po::value<std::string>(&m_assocFilename)->default_value("rgbd_assoc_poses.txt"),
            "Association file, relative to the input directory or absolute")
        ("volume-res", po::value<unsigned int>(&m_volumeRes)->default_value(256),
            "Resolution of the voxel grid (1..1024)")
        ("volume-size", po::value<float>(&m_volumeSize)->default_value(3.0f),
            "Size of the voxel grid in meters")
        ("depth-truncation", po::value<float>(&m_depthTruncation)->default_value(3.0f),
            "Maximum considered distance in meters")
        ("normal-deriv-trunc", po::value<float>(&m_normalDerivTrunc)->default_value(0.3f),
            "Derivative truncation value during normal map calculation in meters")
        ("tsdf-max-trunc", po::value<float>(&m_tsdfMaxTrunc)->default_value(0.03f),
            "Upper truncation value for tsdf in meters")
        ("tsdf-min-trunc", po::value<float>(&m_tsdfMinTrunc)->default_value(0.03f),
            "Lower truncation value for tsdf in meters")
        ("tsdf-max-weight", po::value<float>(&m_tsdfMaxWeight)->default_value(128.0f),
            "Maximum accumulated weight of a voxel")
        ("use-icp", po::value<bool>(&m_useICP)->default_value(true),
            "Enable icp (0 uses the ground truth poses of the dataset)")
        ("headless", po::bool_switch(&m_headless),
            "Do not open any windows")
        ("max-frames", po::value<unsigned int>(&m_maxFrames)->default_value(0),
            "Maximum number of frames to process (0 processes all frames)")
        ("slices-dir", po::value<std::string>(&m_slicesDir)->default_value("slices"),
            "Directory for the TSDF slice images written at the end (empty string disables the output)")
        ("trajectory", po::value<std::string>(&m_trajectoryPath)->default_value(""),
            "File for the estimated camera pose of every frame in the TUM RGB-D format (empty string disables the output)")
        ("opencl-device", po::value<std::string>(&m_openclDevice)->default_value(""),
            "OpenCL device to use, by a part of its name (empty string: the device named by the environment variable "
            "KINFU_OPENCL_DEVICE, otherwise the first GPU, otherwise the first device)");

    po::variables_map vm;
    try
    {
        //Try to populate the option variables
        po::store(po::parse_command_line(argc, argv, desc), vm);

        //If help option is set print help and exit
        if (vm.count("help"))
        {
            std::stringstream ss;
            ss << desc << std::endl;
            throw helpCalled(ss.str());
        }

        po::notify(vm);
    }
    catch (const boost::program_options::required_option &)
    {
        //If help is set and required options are missing, print help
        if (vm.count("help"))
        {
            std::stringstream ss;
            ss << desc << std::endl;
            throw helpCalled(ss.str());
        }
        // If requred parameters are missing and help is missing, rethrow the original error
        throw;
    }

    validate();

    //Print parsed parameters
    std::cout << "Parameters parsed: " <<  std::endl;
    std::cout << "    Filename: " << m_assocFilename << std::endl;
    std::cout << "    m_inputPath: " << m_inputPath << std::endl;
    std::cout << "    m_volumeRes: " << m_volumeRes << std::endl;
    std::cout << "    m_volumeSize: " << m_volumeSize << std::endl;
    std::cout << "    m_depthTruncation: " << m_depthTruncation << std::endl;
    std::cout << "    m_normalDerivTrunc: " << m_normalDerivTrunc << std::endl;
    std::cout << "    m_tsdfMaxTrunc: " << m_tsdfMaxTrunc << std::endl;
    std::cout << "    m_tsdfMinTrunc: " << m_tsdfMinTrunc << std::endl;
    std::cout << "    m_tsdfMaxWeight: " << m_tsdfMaxWeight << std::endl;
    std::cout << "    m_useICP: " << m_useICP << std::endl;
    std::cout << "    m_headless: " << m_headless << std::endl;
    std::cout << "    m_maxFrames: " << m_maxFrames << std::endl;
    std::cout << "    m_slicesDir: " << m_slicesDir << std::endl;
    std::cout << "    m_trajectoryPath: " << m_trajectoryPath << std::endl;
    std::cout << "    m_openclDevice: " << m_openclDevice << std::endl;
}

void paramProvider::validate() const
{
    // The volume is stored in buffers of size volumeRes^3 * 3 which are indexed with 32 bit integers
    if (m_volumeRes == 0 || m_volumeRes > 1024)
        throw std::invalid_argument("volume-res must be in the range 1..1024");
    if (!(m_volumeSize > 0.f))
        throw std::invalid_argument("volume-size must be positive");
    if (!(m_depthTruncation > 0.f))
        throw std::invalid_argument("depth-truncation must be positive");
    if (!(m_normalDerivTrunc > 0.f))
        throw std::invalid_argument("normal-deriv-trunc must be positive");
    if (!(m_tsdfMaxTrunc > 0.f) || !(m_tsdfMinTrunc > 0.f))
        throw std::invalid_argument("tsdf-max-trunc and tsdf-min-trunc must be positive");
    if (!(m_tsdfMaxWeight > 0.f))
        throw std::invalid_argument("tsdf-max-weight must be positive");
}

std::string paramProvider::assocFilename()
{
    return m_assocFilename;
}

std::string paramProvider::inputPath()
{
    return m_inputPath;
}

unsigned int paramProvider::volumeRes()
{
    return m_volumeRes;
}

float paramProvider::volumeSize()
{
    return m_volumeSize;
}

float paramProvider::depthTruncation()
{
    return m_depthTruncation;
}

float paramProvider::normalDerivTrunc()
{
    return m_normalDerivTrunc;
}

float paramProvider::tsdfMaxTrunc()
{
    return m_tsdfMaxTrunc;
}

float paramProvider::tsdfMinTrunc()
{
    return m_tsdfMinTrunc;
}

float paramProvider::tsdfMaxWeight()
{
    return m_tsdfMaxWeight;
}

bool paramProvider::isUseICP()
{
    return m_useICP;
}

bool paramProvider::isHeadless()
{
    return m_headless;
}

unsigned int paramProvider::maxFrames()
{
    return m_maxFrames;
}

std::string paramProvider::slicesDir()
{
    return m_slicesDir;
}

std::string paramProvider::trajectoryPath()
{
    return m_trajectoryPath;
}

std::string paramProvider::openclDevice()
{
    return m_openclDevice;
}

} // namespace kinfu::app
