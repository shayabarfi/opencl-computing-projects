/*#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <chrono>

using namespace std;

const char* kernelSource =
"__kernel void add(__global int* a, __global int* b, __global int* c) {"
"    *c = *a + *b;"
"}";

int main() {

    auto start = chrono::high_resolution_clock::now(); // ⏱ شروع

    int a = 3, b = 5, c = 0;

    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;

    cl_mem d_a, d_b, d_c;

    //Define the Platform
    clGetPlatformIDs(1, &platform, NULL);
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_DEFAULT, 1, &device, NULL);
    context = clCreateContext(NULL, 1, &device, NULL, NULL, NULL);
    queue = clCreateCommandQueue(context, device, 0, NULL);

    //Setup Memory Objects
    d_a = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(int), NULL, NULL);
    d_b = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(int), NULL, NULL);
    d_c = clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof(int), NULL, NULL);

    clEnqueueWriteBuffer(queue, d_a, CL_TRUE, 0, sizeof(int), &a, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, d_b, CL_TRUE, 0, sizeof(int), &b, 0, NULL, NULL);

    //Create and Build Program
    cl_program program = clCreateProgramWithSource(context, 1, &kernelSource, NULL, NULL);
    clBuildProgram(program, 1, &device, NULL, NULL, NULL);

    //Define the Kernel
    cl_kernel kernel = clCreateKernel(program, "add", NULL);

    clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_a);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_b);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_c);


    //Submit Commands
    size_t globalSize = 1;
    clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &globalSize, NULL, 0, NULL, NULL);

    clEnqueueReadBuffer(queue, d_c, CL_TRUE, 0, sizeof(int), &c, 0, NULL, NULL);

    printf("result is %d\n", c);

    auto end = chrono::high_resolution_clock::now(); // ⏱ پایان

    double time_taken =
        chrono::duration_cast<chrono::nanoseconds>(end - start).count();

    time_taken *= 1e-9;

    printf("Time taken: %f sec\n", time_taken);

    // cleanup
    clReleaseMemObject(d_a);
    clReleaseMemObject(d_b);
    clReleaseMemObject(d_c);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    return 0;
}
*/
#include <CL/cl.h>
#include <iostream>
#include <vector>
#include <chrono>
using namespace std;

const char* kernelSource =
"__kernel void vecOps(__global float* a, __global float* b, "
"__global float* add, __global float* sub, "
"__global float* mul, __global float* divv) {"
"   int i = get_global_id(0);"
"   add[i] = a[i] + b[i];"
"   sub[i] = a[i] - b[i];"
"   mul[i] = a[i] * b[i];"
"   divv[i] = a[i] / b[i];"
"}";

int main() {
    int N;
    cout << "Enter N: ";
    cin >> N;

    size_t bytes = N * sizeof(float);

    vector<float> a(N), b(N), add(N), sub(N), mul(N), divv(N);

    for (int i = 0; i < N; i++) {
        a[i] = i + 1;
        b[i] = i + 2;
    }

    cl_int err;

    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;

    err = clGetPlatformIDs(1, &platform, NULL);
    if (err != CL_SUCCESS) {
        cout << "clGetPlatformIDs error: " << err << endl;
        return 1;
    }

    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);
    if (err != CL_SUCCESS) {
        cout << "clGetDeviceIDs error: " << err << endl;
        return 1;
    }

    context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    if (err != CL_SUCCESS) {
        cout << "clCreateContext error: " << err << endl;
        return 1;
    }

    queue = clCreateCommandQueue(context, device, 0, &err);
    if (err != CL_SUCCESS) {
        cout << "clCreateCommandQueue error: " << err << endl;
        return 1;
    }

    cl_mem d_a = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, NULL, &err);
    cl_mem d_b = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, NULL, &err);
    cl_mem d_add = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, NULL, &err);
    cl_mem d_sub = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, NULL, &err);
    cl_mem d_mul = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, NULL, &err);
    cl_mem d_div = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, NULL, &err);

    err = clEnqueueWriteBuffer(queue, d_a, CL_TRUE, 0, bytes, a.data(), 0, NULL, NULL);
    err |= clEnqueueWriteBuffer(queue, d_b, CL_TRUE, 0, bytes, b.data(), 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        cout << "clEnqueueWriteBuffer error: " << err << endl;
        return 1;
    }

    cl_program program = clCreateProgramWithSource(context, 1, &kernelSource, NULL, &err);
    if (err != CL_SUCCESS) {
        cout << "clCreateProgramWithSource error: " << err << endl;
        return 1;
    }

    err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        cout << "clBuildProgram error: " << err << endl;
        size_t log_size;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        vector<char> log(log_size);
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), NULL);
        cout << "Build log:\n" << log.data() << endl;
        return 1;
    }

    cl_kernel kernel = clCreateKernel(program, "vecOps", &err);
    if (err != CL_SUCCESS) {
        cout << "clCreateKernel error: " << err << endl;
        return 1;
    }

    err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_a);
    err |= clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_b);
    err |= clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_add);
    err |= clSetKernelArg(kernel, 3, sizeof(cl_mem), &d_sub);
    err |= clSetKernelArg(kernel, 4, sizeof(cl_mem), &d_mul);
    err |= clSetKernelArg(kernel, 5, sizeof(cl_mem), &d_div);
    if (err != CL_SUCCESS) {
        cout << "clSetKernelArg error: " << err << endl;
        return 1;
    }

    auto start = chrono::high_resolution_clock::now();

    size_t globalSize = N;
    size_t localSize = 32;
    const size_t* localPtr = nullptr;

    if (N % localSize == 0) {
        localPtr = &localSize;
    }
    else {
        cout << "Warning: N is not a multiple of localSize, using NULL for localSize\n";
        localPtr = NULL;
    }

    err = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &globalSize, localPtr, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        cout << "clEnqueueNDRangeKernel error: " << err << endl;
        return 1;
    }

    clFinish(queue);

    auto end = chrono::high_resolution_clock::now();
    double time_taken =
        chrono::duration_cast<chrono::microseconds>(end - start).count();

    cout << "GPU Time: " << time_taken << " ms\n";

    err = clEnqueueReadBuffer(queue, d_add, CL_TRUE, 0, bytes, add.data(), 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        cout << "clEnqueueReadBuffer error: " << err << endl;
        return 1;
    }

    for (int i = 0; i < min(N, 5); i++) {
        cout << add[i] << " ";
    }
    cout << endl;

    return 0;
}
