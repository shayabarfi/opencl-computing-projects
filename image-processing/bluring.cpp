#include <CL/cl.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

const char* kernelSource = R"(
__kernel void blurGray(
    __global unsigned char* Pout,
    __global unsigned char* Pin,
    const int width,
    const int height)
{
    int col = get_global_id(0);
    int row = get_global_id(1);

    if (col >= width || row >= height)
        return;

    int sum = 0;
    int count = 0;

    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {

            int curRow = row + dy;
            int curCol = col + dx;

            if (curRow >= 0 && curRow < height &&
                curCol >= 0 && curCol < width) {

                sum += Pin[curRow * width + curCol];
                count++;
            }
        }
    }

    Pout[row * width + col] = (uchar)(sum / count);
}
)";

int main()
{
    
    cv::Mat img = cv::imread("C:/Users/Administrator/Desktop/cameraman.tiff");

    if (img.empty()) {
        std::cout << "Cannot load image\n";
        return -1;
    }

    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);

    if (!gray.isContinuous())
        gray = gray.clone();

    int width = gray.cols;
    int height = gray.rows;

    cv::Mat blur(height, width, CV_8UC1);

    size_t bufferSize = width * height * sizeof(unsigned char);

    // ---------------- OpenCL Setup ----------------
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;

    clGetPlatformIDs(1, &platform, NULL);
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);

    context = clCreateContext(NULL, 1, &device, NULL, NULL, NULL);
    queue = clCreateCommandQueueWithProperties(context, device, 0, NULL);

    cl_int err;

    cl_mem d_input = clCreateBuffer(context,
        CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        bufferSize, gray.data, &err);

    cl_mem d_output = clCreateBuffer(context,
        CL_MEM_WRITE_ONLY,
        bufferSize, NULL, &err);

    cl_program program = clCreateProgramWithSource(
        context, 1, &kernelSource, NULL, NULL);

    err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);

    if (err != CL_SUCCESS) {
        size_t log_size;
        clGetProgramBuildInfo(program, device,
            CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);

        std::vector<char> log(log_size);
        clGetProgramBuildInfo(program, device,
            CL_PROGRAM_BUILD_LOG, log_size, log.data(), NULL);

        std::cout << "Build log:\n" << log.data() << std::endl;
        return -1;
    }

    cl_kernel kernel = clCreateKernel(program, "blurGray", NULL);

    clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_output);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_input);
    clSetKernelArg(kernel, 2, sizeof(int), &width);
    clSetKernelArg(kernel, 3, sizeof(int), &height);

    auto start = std::chrono::high_resolution_clock::now();

    const size_t localSize[2] = {16, 16};

    size_t globalSize[2];

    globalSize[0] = ((size_t)width + localSize[0] - 1) / localSize[0] * localSize[0];

    globalSize[1] = ((size_t)height + localSize[1] - 1) / localSize[1] * localSize[1];

    errr = clEnqueueNDRangeKernel(queue, kernel, 2, NULL, globalSize, localSize, 0, NULL, NULL);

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

    std::cout << "GPU Time: " << time_taken / 1000.0 << " ms\n";

    clEnqueueReadBuffer(queue,
        d_output,
        CL_TRUE,
        0,
        bufferSize,
        blur.data,
        0,
        NULL,
        NULL);

    cv::imwrite("C:/Users/Administrator/Desktop/output_gray_blur3.png", blur);

    cv::imshow("Gray Input", gray);
    cv::imshow("Blurred (GPU)", blur);
    cv::waitKey(0);

    std::cout << "Done!\n";

    clReleaseMemObject(d_input);
    clReleaseMemObject(d_output);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    return 0;
}
