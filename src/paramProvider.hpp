#ifndef PARAMPROVIDER_HPP
#define PARAMPROVIDER_HPP

#include <boost/program_options.hpp>
#ifdef __APPLE__
    #include "OpenCL/opencl.h"
#else
    #include "CL/cl.h"
#endif
#include <exception>
#include <string>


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
        cl_uint volumeRes();
        cl_float volumeSize();
        cl_float depthTruncation();
        cl_float normalDerivTrunc();
        cl_float tsdfMaxTrunc();
        cl_float tsdfMinTrunc();
        cl_float tsdfMaxWeight();
        bool isUseICP();
        bool isHeadless();
        cl_uint maxFrames();
        std::string slicesDir();
        std::string trajectoryPath();
    private:
        po::options_description desc;
        std::string m_inputPath;
        std::string m_assocFilename;
        cl_uint m_volumeRes;
        cl_float m_volumeSize;
        cl_float m_depthTruncation;
        cl_float m_normalDerivTrunc;
        cl_float m_tsdfMaxTrunc;
        cl_float m_tsdfMinTrunc;
        cl_float m_tsdfMaxWeight;
        bool m_useICP;
        bool m_headless;
        cl_uint m_maxFrames;
        std::string m_slicesDir;
        std::string m_trajectoryPath;
        void validate() const;
};

#endif
