#include <CL/cl.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>

using namespace std;

const char* kernelSource = R"(
__kernel void findPivot(
    __global float* aug, int n, int m, int k,
    __global float* groupMaxVal,
    __global int* groupMaxRow)
{
    int gid = get_global_id(0);
    int lid = get_local_id(0);
    int group = get_group_id(0);

    __local float localVals[256];
    __local int localRows[256];

    float myVal = -1.0f;
    int myRow = -1;

    if (gid < (n-k))
    {
        int row = k + gid;

        myVal = fabs(aug[row*m + k]);
        myRow = row;
    }

    localVals[lid] = myVal;
    localRows[lid] = myRow;

    barrier(CLK_LOCAL_MEM_FENCE);

    for(int stride=128; stride>0; stride>>=1)
    {
        if(lid < stride)
        {
            if(localVals[lid] < localVals[lid+stride])
            {
                localVals[lid] = localVals[lid+stride];
                localRows[lid] = localRows[lid+stride];
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if(lid==0)
    {
        groupMaxVal[group] = localVals[0];
        groupMaxRow[group] = localRows[0];
    }
}

__kernel void swapRows(__global float* aug, int m, int r1, int r2) {
    int col = get_global_id(0);
    if (col < m) {
        float temp = aug[r1 * m + col];
        aug[r1 * m + col] = aug[r2 * m + col];
        aug[r2 * m + col] = temp;
    }
}

__kernel void normalizeRow(__global float* aug, int m, int k) {
    int col = k + get_global_id(0);
     __local float pivot;
    if (col < m) {
        pivot = aug[k * m + k];
        aug[k * m + col] /= pivot;
    }
}

__kernel void eliminateRows(__global float* aug, int n, int m, int k) {
    int i = k + 1 + get_global_id(0);
    int j = k + get_global_id(1);
    __local float factor;
    __local float pivotTile[16];
    int lx = get_local_id(0);

    if (i < n && j < m) {
        pivotTile[lx] = aug[k*m+j];
        
        factor = aug[i * m + k];
        aug[i * m + j] -= factor * aug[k * m + j];
        if (j == k) aug[i * m + j] = 0.0f;
    }
}
)";

void checkError(cl_int err, const string& msg) {
    if (err != CL_SUCCESS) {
        cerr << "Error: " << msg << " (" << err << ")" << endl;
        exit(1);
    }
}

int main() {
    int n;
    cout << "Enter number of equations (n): ";
    cin >> n;

    int m = n + 1;
    vector<float> aug(n * m);

    cout << "Enter augmented matrix row by row (each row has " << m << " numbers):\n";
    for (int i = 0; i < n; i++)
        for (int j = 0; j < m; j++)
            cin >> aug[i * m + j];

    // ---------- OpenCL ----------
    cl_int err;
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;

    err = clGetPlatformIDs(1, &platform, NULL);
    checkError(err, "clGetPlatformIDs");
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);
    if (err == CL_DEVICE_NOT_FOUND) {
        cout << "GPU not found, using CPU\n";
        err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 1, &device, NULL);
    }
    checkError(err, "clGetDeviceIDs");

    context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    checkError(err, "clCreateContext");
    queue = clCreateCommandQueue(context, device, 0, &err);
    checkError(err, "clCreateCommandQueue");

    size_t bytesAug = aug.size() * sizeof(float);
    cl_mem d_aug = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, bytesAug, aug.data(), &err);
    checkError(err, "clCreateBuffer d_aug");

    cl_mem d_pivotRow = clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof(int), NULL, &err);
    checkError(err, "clCreateBuffer d_pivotRow");

    /*new*/
    const size_t PIVOT_LOCAL = 256;

    size_t maxGroups =
    (n + PIVOT_LOCAL - 1) / PIVOT_LOCAL;

    cl_mem d_groupMaxVal =
    clCreateBuffer(
        context,
        CL_MEM_READ_WRITE,
        maxGroups*sizeof(float),
        NULL,
        &err);

    checkError(err,"d_groupMaxVal");

    cl_mem d_groupMaxRow = clCreateBuffer(context, CL_MEM_READ_WRITE, maxGroups*sizeof(int), NULL, &err);

    checkError(err,"d_groupMaxRow");

    cl_program program = clCreateProgramWithSource(context, 1, &kernelSource, NULL, &err);
    checkError(err, "clCreateProgramWithSource");
    err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t logSize;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &logSize);
        vector<char> log(logSize);
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logSize, log.data(), NULL);
        cerr << "Build error:\n" << log.data() << endl;
        exit(1);
    }

    cl_kernel k_findPivot = clCreateKernel(program, "findPivot", &err);
    cl_kernel k_swapRows = clCreateKernel(program, "swapRows", &err);
    cl_kernel k_normalize = clCreateKernel(program, "normalizeRow", &err);
    cl_kernel k_eliminate = clCreateKernel(program, "eliminateRows", &err);
    checkError(err, "clCreateKernel");

    auto start = chrono::high_resolution_clock::now();

    for (int k = 0; k < n; k++) {
        int numRows = n - k;

        // ---------- 1) finding pivot ----------
        const size_t PIVOT_LOCAL = 256;

        size_t globalSize = ((numRows + PIVOT_LOCAL -1) / PIVOT_LOCAL) * PIVOT_LOCAL;

        clSetKernelArg(k_findPivot, 0, sizeof(cl_mem), &d_aug);
        clSetKernelArg(k_findPivot, 1, sizeof(int), &n);
        clSetKernelArg(k_findPivot, 2, sizeof(int), &m);
        clSetKernelArg(k_findPivot, 3, sizeof(int), &k);
        clSetKernelArg(k_findPivot,4,sizeof(cl_mem),&d_groupMaxVal);
        clSetKernelArg(k_findPivot,5,sizeof(cl_mem),&d_groupMaxRow);
        checkError(err, "findPivot");
        err = clEnqueueNDRangeKernel( queue, k_findPivot, 1, NULL, &globalSize, &PIVOT_LOCAL, 0, NULL, NULL);

        size_t numGroups = globalSize / PIVOT_LOCAL;

        vector<float> hostMaxVal(numGroups);
        vector<int> hostMaxRow(numGroups);

        clEnqueueReadBuffer( queue, d_groupMaxVal, CL_TRUE, 0, numGroups*sizeof(float), hostMaxVal.data(), 0, NULL, NULL);

        clEnqueueReadBuffer( queue, d_groupMaxRow, CL_TRUE, 0, numGroups*sizeof(int), hostMaxRow.data(), 0, NULL, NULL);

        float bestVal = -1.0f;
        int pivotRowHost = -1;

        for(size_t g=0; g<numGroups; g++)
        {
            if(hostMaxVal[g] > bestVal)
            {
                bestVal = hostMaxVal[g];
                pivotRowHost = hostMaxRow[g];
            }
        }
        checkError(err, "read pivotRow");
        if (pivotRowHost == -1) {
            cerr << "Matrix is singular!\n";
            return 1;
        }

        // ---------- 2) swaping rows ----------
        if (pivotRowHost != k) {
            clSetKernelArg(k_swapRows, 0, sizeof(cl_mem), &d_aug);
            clSetKernelArg(k_swapRows, 1, sizeof(int), &m);
            clSetKernelArg(k_swapRows, 2, sizeof(int), &k);
            clSetKernelArg(k_swapRows, 3, sizeof(int), &pivotRowHost);

            const size_t SWAP_LOCAL = 64;

            size_t swapGlobal = ((m + SWAP_LOCAL -1) / SWAP_LOCAL) * SWAP_LOCAL;

            clEnqueueNDRangeKernel( queue, k_swapRows, 1, NULL, &swapGlobal, &SWAP_LOCAL, 0, NULL, NULL);
            checkError(err, "swapRows");
        }

        // ---------- 3) normalize ----------
        int colsToNorm = m - k;
        clSetKernelArg(k_normalize, 0, sizeof(cl_mem), &d_aug);
        clSetKernelArg(k_normalize, 1, sizeof(int), &m);
        clSetKernelArg(k_normalize, 2, sizeof(int), &k);

        const size_t NORM_LOCAL = 64;

        size_t normGlobal = ((colsToNorm + NORM_LOCAL -1) / NORM_LOCAL)  * NORM_LOCAL;

        clEnqueueNDRangeKernel( queue, k_normalize, 1, NULL, &normGlobal, &NORM_LOCAL,  0, NULL, NULL);
        checkError(err, "normalizeRow");

        // ---------- 4) eliminate ----------
        int numRowsBelow = n - k - 1;
        if (numRowsBelow > 0) {

            size_t elimLocal[2] = {16, 16};

            size_t elimGlobal[2] = { ((numRowsBelow + 15)/16)*16, ((colsToNorm + 15)/16)*16};

            clSetKernelArg(k_eliminate, 0, sizeof(cl_mem), &d_aug);
            clSetKernelArg(k_eliminate, 1, sizeof(int), &n);
            clSetKernelArg(k_eliminate, 2, sizeof(int), &m);
            clSetKernelArg(k_eliminate, 3, sizeof(int), &k);

            clEnqueueNDRangeKernel( queue, k_eliminate, 2, NULL, elimGlobal, elimLocal, 0, NULL, NULL);

            checkError(err, "eliminateRows");
        }
    }

    clFinish(queue);
    auto end = chrono::high_resolution_clock::now();
    double gpuTime = chrono::duration_cast<chrono::microseconds>(end - start).count() / 1000.0;
    cout << "GPU elimination time: " << gpuTime << " ms\n";

    // ---------- reading from GPU ----------
    vector<float> finalAug(aug.size());
    err = clEnqueueReadBuffer(queue, d_aug, CL_TRUE, 0, bytesAug, finalAug.data(), 0, NULL, NULL);
    checkError(err, "read finalAug");

    // ----------  Back substitution on CPU  ----------
    vector<float> x(n);
    for (int i = n - 1; i >= 0; i--) {
        float sum = finalAug[i * m + n];
        for (int j = i + 1; j < n; j++)
            sum -= finalAug[i * m + j] * x[j];
        x[i] = sum;
    }

    cout << "\nSolution:\n";
    for (int i = 0; i < n; i++)
        cout << "x" << i + 1 << " = " << x[i] << endl;

    
    clReleaseMemObject(d_aug);
    clReleaseMemObject(d_pivotRow);
    clReleaseKernel(k_findPivot);
    clReleaseKernel(k_swapRows);
    clReleaseKernel(k_normalize);
    clReleaseKernel(k_eliminate);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    clReleaseMemObject(d_groupMaxVal);
    clReleaseMemObject(d_groupMaxRow);

    return 0;
}