#pragma once

#include <exception>
#include <string>

#include <boost/program_options.hpp>

namespace kinfu::app {

namespace po = boost::program_options;

// Thrown when --help is given. what() contains the help text.
class helpCalled: public std::exception
{
    private:
        std::string message;
    public:
        helpCalled(std::string message) : message(message) {};
        virtual const char* what() const throw()
        {
            return message.c_str();
        }
};

class paramProvider
{
    public:
        // Throws helpCalled for --help and std::invalid_argument / po::error for invalid input
        paramProvider(const int argc, const char * const argv[]);
        std::string inputPath();
        std::string assocFilename();
        unsigned int volumeRes();
        float volumeSize();
        float depthTruncation();
        float normalDerivTrunc();
        float tsdfMaxTrunc();
        float tsdfMinTrunc();
        float tsdfMaxWeight();
        bool isUseICP();
        bool isHeadless();
        unsigned int maxFrames();
        std::string slicesDir();
        std::string trajectoryPath();
        std::string openclDevice();
    private:
        po::options_description desc;
        std::string m_inputPath;
        std::string m_assocFilename;
        unsigned int m_volumeRes;
        float m_volumeSize;
        float m_depthTruncation;
        float m_normalDerivTrunc;
        float m_tsdfMaxTrunc;
        float m_tsdfMinTrunc;
        float m_tsdfMaxWeight;
        bool m_useICP;
        bool m_headless;
        unsigned int m_maxFrames;
        std::string m_slicesDir;
        std::string m_trajectoryPath;
        std::string m_openclDevice;
        void validate() const;
};

} // namespace kinfu::app
