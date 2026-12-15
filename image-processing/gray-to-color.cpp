#include <CL/cl.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <chrono>


const char* kernelSource = R"(
__kernel void colorToGreyscaleConvertion(
    __global unsigned char *Pout,
    __global unsigned char *Pin,
    const int width,
    const int height)
{
    int Col = get_global_id(0);
    int Row = get_global_id(1);

    if (Col < width && Row < height)
    {
        int greyOffset = Row * width + Col;
        int rgbOffset = greyOffset * 3;

        unsigned char r = Pin[rgbOffset + 2];
        unsigned char g = Pin[rgbOffset + 1];
        unsigned char b = Pin[rgbOffset + 0];

        Pout[greyOffset] = (uchar)(0.21f*r + 0.71f*g + 0.07f*b);
    }
}
)";

int main()
{
    cv::Mat img = cv::imread("C:\\Users\\Administrator\\Desktop\\lena512color.tiff");
    if (img.empty()) {
        std::cout << "Cannot load image\n";
        return -1;
    }

    int width = img.cols;
    int height = img.rows;

    cv::Mat gray(height, width, CV_8UC1);

    unsigned char* inputData = img.data;
    unsigned char* outputData = gray.data;

    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;

    clGetPlatformIDs(1, &platform, NULL);
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);

    context = clCreateContext(NULL, 1, &device, NULL, NULL, NULL);
    queue = clCreateCommandQueueWithProperties(context, device, 0, NULL);

    size_t inputSize = width * height * 3;
    size_t outputSize = width * height;

    cl_mem d_input = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        inputSize, inputData, NULL);

    cl_mem d_output = clCreateBuffer(context, CL_MEM_WRITE_ONLY,
        outputSize, NULL, NULL);

    cl_program program = clCreateProgramWithSource(context, 1, &kernelSource, NULL, NULL);

    cl_int err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);

    if (err != CL_SUCCESS) {
        size_t log_size;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);

        std::vector<char> log(log_size);
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), NULL);

        std::cout << "Build log:\n" << log.data() << std::endl;
        return -1;
    }

    cl_kernel kernel = clCreateKernel(program, "colorToGreyscaleConvertion", NULL);

    clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_output);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_input);
    clSetKernelArg(kernel, 2, sizeof(int), &width);
    clSetKernelArg(kernel, 3, sizeof(int), &height);

    auto start = std::chrono::high_resolution_clock::now();

    /*
    size_t globalSize[2] = { (size_t)width, (size_t)height };

    clEnqueueNDRangeKernel(queue, kernel, 2, NULL, globalSize, NULL, 0, NULL, NULL);
*/

// NDRange Configuration

const size_t localSize[2] = {16, 16};

size_t globalSize[2];

globalSize[0] = ((size_t)width  + localSize[0] - 1) / localSize[0] * localSize[0];

globalSize[1] = ((size_t)height + localSize[1] - 1) / localSize[1] * localSize[1];

// Kernel Launch

cl_int errr = clEnqueueNDRangeKernel(queue, kernel, 2, NULL, globalSize, localSize, 0, NULL, NULL);

if (errr != CL_SUCCESS)
{
    std::cout << "Kernel Launch Error : "
              << err << std::endl;
    return -1;
}
    clFinish(queue);

    auto end = std::chrono::high_resolution_clock::now();
    double time_taken =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

    std::cout << "GPU Time: " << time_taken << " ms\n";

    clEnqueueReadBuffer(queue, d_output, CL_TRUE, 0, outputSize, outputData, 0, NULL, NULL);

    cv::imwrite("output.png", gray);

    cv::imshow("Input", img);
    cv::imshow("Output", gray);
    cv::waitKey(0);


    bool ok = cv::imwrite("C:/Users/Administrator/Desktop/output0.png", gray);

    if (ok)
        std::cout << "Image saved successfully!\n";
    else
        std::cout << "Saving failed!\n";


    std::cout << "Done! output.png saved\n";

    clReleaseMemObject(d_input);
    clReleaseMemObject(d_output);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    return 0;
}