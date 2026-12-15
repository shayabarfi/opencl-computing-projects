/*
#include <CL/cl.h>
#include <iostream>
#include <vector>

void printDeviceInfo(cl_device_id device)
{
    char name[128];
    char vendor[128];
    char version[128];
    char driver[128];

    cl_uint computeUnits;
    cl_uint maxWorkItemDims;
    size_t maxWorkItemSizes[3];

    cl_ulong globalMem;
    cl_ulong localMem;
    cl_ulong constantMem;

    cl_uint clockFreq;
    cl_uint warpSize = 0; // OpenCL doesn't guarantee warp

    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, NULL);
    clGetDeviceInfo(device, CL_DEVICE_VENDOR, sizeof(vendor), vendor, NULL);
    clGetDeviceInfo(device, CL_DEVICE_VERSION, sizeof(version), version, NULL);
    clGetDeviceInfo(device, CL_DRIVER_VERSION, sizeof(driver), driver, NULL);

    clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(computeUnits), &computeUnits, NULL);
    clGetDeviceInfo(device, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(clockFreq), &clockFreq, NULL);

    clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(globalMem), &globalMem, NULL);
    clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(localMem), &localMem, NULL);
    clGetDeviceInfo(device, CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE, sizeof(constantMem), &constantMem, NULL);

    clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, sizeof(maxWorkItemDims), &maxWorkItemDims, NULL);
    clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof(maxWorkItemSizes), &maxWorkItemSizes, NULL);

    std::cout << "\n=============================\n";
    std::cout << "Device Name: " << name << "\n";
    std::cout << "Vendor: " << vendor << "\n";
    std::cout << "OpenCL Version: " << version << "\n";
    std::cout << "Driver Version: " << driver << "\n";

    std::cout << "\n--- Compute Info ---\n";
    std::cout << "Compute Units (SM-like): " << computeUnits << "\n";
    std::cout << "Max Clock Frequency: " << clockFreq << " MHz\n";

    std::cout << "\n--- Memory ---\n";
    std::cout << "Global Memory: " << globalMem / (1024 * 1024) << " MB\n";
    std::cout << "Local Memory (Shared-like): " << localMem / 1024 << " KB\n";
    std::cout << "Constant Memory: " << constantMem / 1024 << " KB\n";

    std::cout << "\n--- Work Group ---\n";
    std::cout << "Max Work Item Dimensions: " << maxWorkItemDims << "\n";
    std::cout << "Max Work Item Sizes: ";
    for (int i = 0; i < maxWorkItemDims; i++)
        std::cout << maxWorkItemSizes[i] << " ";
    std::cout << "\n";

    std::cout << "Warp Size (not guaranteed in OpenCL): " << warpSize << "\n";
}

int main()
{
    cl_uint platformCount;
    cl_platform_id platforms[10];

    clGetPlatformIDs(10, platforms, &platformCount);

    std::cout << "Number of platforms: " << platformCount << "\n";

    int gpuCount = 0;

    for (cl_uint i = 0; i < platformCount; i++)
    {
        cl_uint deviceCount;
        cl_device_id devices[10];

        clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, 10, devices, &deviceCount);

        gpuCount += deviceCount;

        for (cl_uint j = 0; j < deviceCount; j++)
        {
            printDeviceInfo(devices[j]);
        }
    }

    std::cout << "\nTotal devices (GPU/CPU): " << gpuCount << "\n";

    return 0;
}
*/

#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <cctype>

// Include OpenCL headers
#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

// Helper function to check OpenCL API call status
void checkError(cl_int err, const std::string& operation) {
    if (err != CL_SUCCESS) {
        std::cerr << "Error during operation '" << operation << "': " << err << std::endl;
        // In a real application, you'd likely want to exit or throw an exception
    }
}

// Function to format memory sizes into human-readable strings (KB, MB, GB)
std::string formatMemorySize(cl_ulong size) {
    std::ostringstream oss;
    if (size < 1024) {
        oss << size << " Bytes";
    }
    else if (size < 1024ULL * 1024ULL) {
        oss << std::fixed << std::setprecision(2) << static_cast<double>(size) / 1024.0 << " KB";
    }
    else if (size < 1024ULL * 1024ULL * 1024ULL) {
        oss << std::fixed << std::setprecision(2) << static_cast<double>(size) / (1024.0 * 1024.0) << " MB";
    }
    else {
        oss << std::fixed << std::setprecision(2) << static_cast<double>(size) / (1024.0 * 1024.0 * 1024.0) << " GB";
    }
    return oss.str();
}

int main() {
    cl_int err;
    cl_uint numPlatforms;
    cl_uint numDevices = 0;

    // 1. Get number of platforms
    err = clGetPlatformIDs(0, nullptr, &numPlatforms);
    checkError(err, "clGetPlatformIDs (count)");
    if (numPlatforms == 0) {
        std::cerr << "No OpenCL platforms found." << std::endl;
        return 1;
    }

    std::vector<cl_platform_id> platforms(numPlatforms);
    err = clGetPlatformIDs(numPlatforms, platforms.data(), nullptr);
    checkError(err, "clGetPlatformIDs (get)");

    std::vector<cl_device_id> gpuDevices;
    std::vector<std::string> gpuDeviceNames;

    // Iterate over platforms to find GPU devices
    for (cl_uint i = 0; i < numPlatforms; ++i) {
        cl_uint numDevicesOnPlatform;
        // Try to get GPU devices first
        // CL_DEVICE_NOT_FOUND is a standard error, so we don't need KHR extension for it.
        err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 0, nullptr, &numDevicesOnPlatform);

        if (err == CL_SUCCESS && numDevicesOnPlatform > 0) {
            std::vector<cl_device_id> devicesOnPlatform(numDevicesOnPlatform);
            err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, numDevicesOnPlatform, devicesOnPlatform.data(), nullptr);
            checkError(err, "clGetDeviceIDs (get GPUs)");

            for (cl_uint j = 0; j < numDevicesOnPlatform; ++j) {
                // Get device name
                char deviceNameBuffer[1024];
                err = clGetDeviceInfo(devicesOnPlatform[j], CL_DEVICE_NAME, sizeof(deviceNameBuffer), deviceNameBuffer, nullptr);
                if (err == CL_SUCCESS) {
                    gpuDevices.push_back(devicesOnPlatform[j]);
                    gpuDeviceNames.push_back(deviceNameBuffer);
                    numDevices++;
                }
                else {
                    checkError(err, "clGetDeviceInfo (CL_DEVICE_NAME)");
                }
            }
        }
        else if (err != CL_DEVICE_NOT_FOUND) { // Ignore only CL_DEVICE_NOT_FOUND, but report others
            checkError(err, "clGetDeviceIDs (get GPUs)");
        }
    }

    // If no dedicated GPUs found, try to get any available device (CPU/Integrated GPU)
    if (numDevices == 0) {
        std::cerr << "No dedicated GPU devices found. Trying to find any OpenCL device..." << std::endl;
        for (cl_uint i = 0; i < numPlatforms; ++i) {
            cl_uint numDevicesOnPlatform;
            err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, 0, nullptr, &numDevicesOnPlatform);
            if (err == CL_SUCCESS && numDevicesOnPlatform > 0) {
                std::vector<cl_device_id> devicesOnPlatform(numDevicesOnPlatform);
                err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, numDevicesOnPlatform, devicesOnPlatform.data(), nullptr);
                checkError(err, "clGetDeviceIDs (get ALL devices)");

                for (cl_uint j = 0; j < numDevicesOnPlatform; ++j) {
                    char deviceNameBuffer[1024];
                    err = clGetDeviceInfo(devicesOnPlatform[j], CL_DEVICE_NAME, sizeof(deviceNameBuffer), deviceNameBuffer, nullptr);
                    // Check device type to prioritize non-CPU devices if possible
                    cl_device_type deviceType;
                    clGetDeviceInfo(devicesOnPlatform[j], CL_DEVICE_TYPE, sizeof(cl_device_type), &deviceType, nullptr);

                    if (err == CL_SUCCESS && (deviceType & CL_DEVICE_TYPE_GPU) || (deviceType & CL_DEVICE_TYPE_ACCELERATOR)) {
                        if (std::find(gpuDevices.begin(), gpuDevices.end(), devicesOnPlatform[j]) == gpuDevices.end()) {
                            gpuDevices.push_back(devicesOnPlatform[j]);
                            gpuDeviceNames.push_back(std::string(deviceNameBuffer) + " (Type: GPU/Accelerator)");
                            numDevices++;
                        }
                    }
                    else if (err == CL_SUCCESS && (deviceType & CL_DEVICE_TYPE_CPU) && numDevices == 0) {
                        // Only add CPU if no other devices were found yet
                        if (std::find(gpuDevices.begin(), gpuDevices.end(), devicesOnPlatform[j]) == gpuDevices.end()) {
                            gpuDevices.push_back(devicesOnPlatform[j]);
                            gpuDeviceNames.push_back(std::string(deviceNameBuffer) + " (Type: CPU)");
                            numDevices++;
                        }
                    }
                }
            }
        }
    }


    if (numDevices == 0) {
        std::cerr << "No OpenCL devices (GPU or CPU) found." << std::endl;
        return 1;
    }

    std::cout << "Total OpenCL Devices Found: " << numDevices << std::endl;
    std::cout << "----------------------------------------" << std::endl;

    // Process each device
    for (cl_uint i = 0; i < gpuDevices.size(); ++i) {
        cl_device_id device = gpuDevices[i];
        std::cout << "Device " << (i + 1) << "/" << gpuDevices.size() << ": " << gpuDeviceNames[i] << std::endl;
        std::cout << "----------------------------------------" << std::endl;

        // --- Information Extraction ---

        // 1. Max number of threads per block (Work-group size)
        cl_ulong maxWorkGroupSize;
        err = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(cl_ulong), &maxWorkGroupSize, nullptr);
        checkError(err, "clGetDeviceInfo (CL_DEVICE_MAX_WORK_GROUP_SIZE)");
        std::cout << "Max Threads per Block (Work-group Size): " << maxWorkGroupSize << std::endl;

        // 2. Compute Units (often map to SMs, but not always 1:1)
        cl_uint maxComputeUnits;
        err = clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cl_uint), &maxComputeUnits, nullptr);
        checkError(err, "clGetDeviceInfo (CL_DEVICE_MAX_COMPUTE_UNITS)");
        std::cout << "Compute Units (e.g., SMs): " << maxComputeUnits << std::endl;

        // 3. Max Work-items per Work-group Dimension
        cl_uint maxWorkItemDimensions;
        err = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, sizeof(cl_uint), &maxWorkItemDimensions, nullptr);
        checkError(err, "clGetDeviceInfo (CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS)");

        std::vector<size_t> maxWorkItemSizes(maxWorkItemDimensions);
        err = clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof(size_t) * maxWorkItemDimensions, maxWorkItemSizes.data(), nullptr);
        checkError(err, "clGetDeviceInfo (CL_DEVICE_MAX_WORK_ITEM_SIZES)");

        std::cout << "Max Work-item Dimensions: " << maxWorkItemDimensions << std::endl;
        std::cout << "Max Work-items per Dimension (per Block): ";
        for (cl_uint dim = 0; dim < maxWorkItemDimensions; ++dim) {
            std::cout << maxWorkItemSizes[dim] << (dim == maxWorkItemDimensions - 1 ? "" : ", ");
        }
        std::cout << std::endl;

        // 4. Processor Clock Frequency (in MHz)
        cl_uint clockFrequency;
        err = clGetDeviceInfo(device, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(cl_uint), &clockFrequency, nullptr);
        checkError(err, "clGetDeviceInfo (CL_DEVICE_MAX_CLOCK_FREQUENCY)");
        std::cout << "Processor Clock Frequency: " << clockFrequency << " MHz" << std::endl;

        // 5. Warp Size / Wavefront Size
        cl_uint warpSize = 0;
        char vendorNameBuffer[1024];
        err = clGetDeviceInfo(device, CL_DEVICE_VENDOR, sizeof(vendorNameBuffer), vendorNameBuffer, nullptr);
        std::string vendor(vendorNameBuffer);

        if (vendor.find("NVIDIA") != std::string::npos) {
            warpSize = 32; // Standard NVIDIA Warp size
        }
        else if (vendor.find("AMD") != std::string::npos) {
            warpSize = 64; // Standard AMD Wavefront size
        }
        // For Intel and others, it's less standardized or not directly comparable.

        if (warpSize > 0) {
            std::cout << "Warp / Wavefront Size (Inferred): " << warpSize << std::endl;
        }
        else {
            std::cout << "Warp / Wavefront Size: Not directly available via standard OpenCL. Vendor specific." << std::endl;
        }

        // 6. Global Memory Size
        cl_ulong globalMemorySize;
        err = clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(cl_ulong), &globalMemorySize, nullptr);
        checkError(err, "clGetDeviceInfo (CL_DEVICE_GLOBAL_MEM_SIZE)");
        std::cout << "Global Memory Size: " << formatMemorySize(globalMemorySize) << std::endl;

        // 7. Local Memory Size (Shared Memory)
        cl_ulong localMemorySize;
        err = clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(cl_ulong), &localMemorySize, nullptr);
        checkError(err, "clGetDeviceInfo (CL_DEVICE_LOCAL_MEM_SIZE)");
        std::cout << "Local Memory Size (Shared Memory): " << formatMemorySize(localMemorySize) << std::endl;

        // 8. Constant Memory Size
        cl_ulong constantMemorySize;
        err = clGetDeviceInfo(device, CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE, sizeof(cl_ulong), &constantMemorySize, nullptr);
        checkError(err, "clGetDeviceInfo (CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE)");
        std::cout << "Constant Memory Size: " << formatMemorySize(constantMemorySize) << std::endl;

        // 9. Registers Per Block (Work-group)
        cl_ulong regsPerBlock = 0;
#ifdef CL_DEVICE_MAX_REGISTERS_PER_BLOCK_NV // Check if this non-standard define is available
        // This is a non-standard NVIDIA extension.
        err = clGetDeviceInfo(device, CL_DEVICE_MAX_REGISTERS_PER_BLOCK_NV, sizeof(cl_ulong), &regsPerBlock, nullptr);
        if (err == CL_SUCCESS) {
            std::cout << "Registers Per Block (NV Extension): " << regsPerBlock << std::endl;
        }
        else {
            // If the extension is defined but fails, it might not be supported on this specific device/driver.
            std::cout << "Registers Per Block (NV Extension): Query failed or not supported on this device." << std::endl;
        }
#else
        // If the define itself is not present in the headers.
        std::cout << "Registers Per Block: Not available via standard OpenCL (requires vendor extension)." << std::endl;
#endif

        // 10. Memory Clock Rate - Not directly exposed in standard OpenCL.
        std::cout << "Memory Clock Rate: Not directly available via standard OpenCL." << std::endl;

        // 11. Max Memory Bandwidth - Not directly exposed in standard OpenCL.
        // Typically calculated or requires vendor-specific tools/APIs.
        std::cout << "Max Memory Bandwidth: Not directly available via standard OpenCL." << std::endl;


        // 12. Compute Capability (major/minor) - Approximated from OpenCL Version
        char openCLVersionBuffer[1024];
        err = clGetDeviceInfo(device, CL_DEVICE_VERSION, sizeof(openCLVersionBuffer), openCLVersionBuffer, nullptr);
        if (err == CL_SUCCESS) {
            std::string versionStr(openCLVersionBuffer);
            // Example: "OpenCL 3.0 AMD CUSTOM ..."
            size_t versionStart = versionStr.find("OpenCL ");
            if (versionStart != std::string::npos) {
                std::string versionNumPart = versionStr.substr(versionStart + 7); // "7" is length of "OpenCL "
                size_t firstDot = versionNumPart.find('.');
                size_t firstSpace = versionNumPart.find(' '); // Find space after minor version
                if (firstDot != std::string::npos && firstSpace != std::string::npos) {
                    std::string majorStr = versionNumPart.substr(0, firstDot);
                    std::string minorStr = versionNumPart.substr(firstDot + 1, firstSpace - (firstDot + 1));

                    try {
                        cl_uint major = std::stoul(majorStr);
                        cl_uint minor = std::stoul(minorStr);
                        std::cout << "Approximate Compute Capability (based on OpenCL Version): " << major << "." << minor << std::endl;
                    }
                    catch (const std::exception& e) {
                        std::cerr << "Warning: Could not parse OpenCL version string '" << versionNumPart << "' for Compute Capability hint. Reason: " << e.what() << std::endl;
                        std::cout << "Compute Capability: Could not parse OpenCL version." << std::endl;
                    }
                }
                else {
                    std::cout << "Compute Capability: Could not parse OpenCL version string format." << std::endl;
                }
            }
            else {
                std::cout << "Compute Capability: OpenCL version string format unexpected." << std::endl;
            }
        }
        else {
            checkError(err, "clGetDeviceInfo (CL_DEVICE_VERSION)");
            std::cout << "Compute Capability: Could not retrieve OpenCL version." << std::endl;
        }

        // --- Derived Information ---
        // Max Threads per SM (Approximation)
        if (maxComputeUnits > 0) {
            cl_ulong threadsPerSM = maxWorkGroupSize / maxComputeUnits;
            std::cout << "Max Threads per SM (Approximate): " << threadsPerSM << std::endl;
        }

        // Max blocks per grid dimension is not a fixed value in OpenCL.
        std::cout << "Max Blocks per Grid Dimension: Not directly queryable via standard OpenCL." << std::endl;

        std::cout << "\n"; // Separator between devices
    }

    return 0;
}

