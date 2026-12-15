#include <CL/cl.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

const char* kernelSource = R"(
__kernel void binaryQuantization(
    __global unsigned char* output,
    __global unsigned char* input,
    const int width,
    const int height)
{
    int x = get_global_id(0);
    int y = get_global_id(1);

    // Ensure the indices are within bounds
    if (x < width && y < height)
    {
        // Calculate the 1D index for a grayscale image
        int idx = y * width + x;

        unsigned char pixel = input[idx];

        // Apply binary quantization: > 128 becomes 255, <= 128 becomes 0
        // The original prompt mentioned mapping to 256, but unsigned char max is 255.
        if (pixel > 128)
            output[idx] = 255; // Map to white
        else
            output[idx] = 0;   // Map to black
    }
}
)";

int main()
{
    
    cv::Mat img = cv::imread("C:\\Users\\Administrator\\Desktop\\lena512color.tiff");

    if (img.empty()) {
        std::cout << "Error: Image not found or could not be loaded!\n";
        return -1;
    }

    cv::Mat gray_img;
    // Explicitly convert to grayscale to ensure single channel input for OpenCL kernel
    if (img.channels() > 1) {
        cv::cvtColor(img, gray_img, cv::COLOR_BGR2GRAY);
        std::cout << "Image was color, converted to grayscale.\n";
    }
    else {
        // Image is already grayscale
        gray_img = img;
        std::cout << "Image is already grayscale.\n";
    }

    int width = gray_img.cols;
    int height = gray_img.rows;

    // Create the output matrix with the same dimensions and type (8-bit, 1 channel)
    cv::Mat output(height, width, CV_8UC1);

    unsigned char* inputData = gray_img.data; 
    unsigned char* outputData = output.data;

    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    cl_int err; 

    // 1. Platform
    err = clGetPlatformIDs(1, &platform, NULL);
    if (err != CL_SUCCESS) { std::cerr << "Error getting platform ID: " << err << std::endl; return -1; }

    // 2. Device
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &device, NULL);
    if (err != CL_SUCCESS) { std::cerr << "Error getting device ID: " << err << std::endl; return -1; }

    // 3. Context
    cl_context_properties properties[] = { CL_CONTEXT_PLATFORM, (cl_context_properties)platform, 0 };
    context = clCreateContext(properties, 1, &device, NULL, NULL, &err);
    if (err != CL_SUCCESS) { std::cerr << "Error creating context: " << err << std::endl; return -1; }

    // 4. Command Queue
    queue = clCreateCommandQueueWithProperties(context, device, 0, &err);
    if (err != CL_SUCCESS) { std::cerr << "Error creating command queue: " << err << std::endl; return -1; }

    // Calculate image size in bytes for the grayscale image
    size_t imgSizeBytes = width * height * sizeof(unsigned char);

    // Create input buffer on the device
    cl_mem d_input = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        imgSizeBytes, inputData, &err);
    if (err != CL_SUCCESS) { std::cerr << "Error creating input buffer: " << err << std::endl; return -1; }

    // Create output buffer on the device
    cl_mem d_output = clCreateBuffer(context, CL_MEM_WRITE_ONLY,
        imgSizeBytes, NULL, &err);
    if (err != CL_SUCCESS) { std::cerr << "Error creating output buffer: " << err << std::endl; return -1; }

    // Create program from source
    cl_program program = clCreateProgramWithSource(context, 1, &kernelSource, NULL, &err);
    if (err != CL_SUCCESS) { std::cerr << "Error creating program: " << err << std::endl; return -1; }

    // Build the program for the device
    err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS)
    {
        std::cerr << "Error building program: " << err << std::endl;
        size_t log_size;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        std::vector<char> log(log_size);
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), NULL);
        std::cerr << "Build Log:\n" << log.data() << std::endl;

        clReleaseMemObject(d_input);
        clReleaseMemObject(d_output);
        clReleaseProgram(program);
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
        return -1;
    }

    // Create the kernel object
    cl_kernel kernel = clCreateKernel(program, "binaryQuantization", &err);
    if (err != CL_SUCCESS) { std::cerr << "Error creating kernel: " << err << std::endl; return -1; }

    // Set kernel arguments
    err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_output);
    if (err != CL_SUCCESS) { std::cerr << "Error setting kernel arg 0: " << err << std::endl; return -1; }
    err = clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_input);
    if (err != CL_SUCCESS) { std::cerr << "Error setting kernel arg 1: " << err << std::endl; return -1; }
    err = clSetKernelArg(kernel, 2, sizeof(int), &width);
    if (err != CL_SUCCESS) { std::cerr << "Error setting kernel arg 2: " << err << std::endl; return -1; }
    err = clSetKernelArg(kernel, 3, sizeof(int), &height);
    if (err != CL_SUCCESS) { std::cerr << "Error setting kernel arg 3: " << err << std::endl; return -1; }

    // Manual NDRange Configuration
    const size_t localWorkSize[2] = {16, 16};

    size_t globalWorkSize[2];

    globalWorkSize[0] = ((size_t)width + localWorkSize[0] - 1) / localWorkSize[0] * localWorkSize[0];

    globalWorkSize[1] = ((size_t)height + localWorkSize[1] - 1) / localWorkSize[1] * localWorkSize[1];

    // Launch Kernel
    err = clEnqueueNDRangeKernel(queue, kernel, 2, NULL, globalWorkSize, localWorkSize, 0, NULL, NULL);

    if (err != CL_SUCCESS)
    {
        std::cerr << "Error enqueuing kernel: "
                << err << std::endl;
        return -1;
    }

    clFinish(queue);

    err = clEnqueueReadBuffer(queue, d_output, CL_TRUE, 0, imgSizeBytes, outputData, 0, NULL, NULL);
    if (err != CL_SUCCESS) { std::cerr << "Error reading output buffer: " << err << std::endl; return -1; }

    if (!cv::imwrite("binary_output.png", output)) {
        std::cerr << "Error: Failed to save binary_output.png" << std::endl;
    }
    else {
        std::cout << "Binary image saved successfully as binary_output.png\n";
    }

    cv::imshow("Original (Grayscale)", gray_img); // Display the confirmed grayscale input
    cv::imshow("Binary Quantized", output);       // Display the processed binary output

    cv::waitKey(0);

    clReleaseMemObject(d_input);
    clReleaseMemObject(d_output);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    std::cout << "OpenCL resources released. Processing complete.\n";

    return 0;
}
