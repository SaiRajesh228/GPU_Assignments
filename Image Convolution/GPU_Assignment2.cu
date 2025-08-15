#include <chrono>
#include <fstream>
#include <iostream>
#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>  //Excluded this as it is not working in windows system

using namespace std;

using std::cin;
using std::cout;

typedef long long ll;

__global__ void dkernel(long int *matrix, long int *filter, long int *result, int h, int w, int c, int r, int s, int k)
{
    
    extern __shared__ long int sharedFilter[];
    
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int filterID = blockIdx.z;
    
    int row = bx * blockDim.x + tx;
    int col = by * blockDim.y + ty;
    
    
    int filterBase = filterID * c * r * s;
    
    
    for (int channelIdx = 0; channelIdx < c; channelIdx++) {
        int threadIdx = tx * blockDim.y + ty;
        int filterElements = r * s;
        
        for (int i = threadIdx; i < filterElements; i += blockDim.x * blockDim.y) {
            int filterRow = i / s;
            int filterCol = i % s;
            int sharedIdx = (channelIdx * r + filterRow) * s + filterCol;
            int globalFilterIdx = filterBase + (channelIdx * r + filterRow) * s + filterCol;
            
            sharedFilter[sharedIdx] = filter[globalFilterIdx];
        }
    }
    
    __syncthreads();
    
    if (row < h && col < w) {
        long int sum = 0;
        
        for (int channelIdx = 0; channelIdx < c; channelIdx++) {
            for (int i = 0; i < r; i++) {
                int inputRow = row + i - (r >> 1); // Bit shift instead of division
                
                for (int j = 0; j < s; j++) {
                    int inputCol = col + j - (s >> 1); // Bit shift instead of division
                    
                    // Boundary check
                    if (inputRow >= 0 && inputRow < h && inputCol >= 0 && inputCol < w) {
                        
                        int inputIdx = channelIdx * h * w + inputRow * w + inputCol;
                        int filterSharedIdx = channelIdx * r * s + i * s + j;
                        
                        sum += matrix[inputIdx] * sharedFilter[filterSharedIdx];
                    }
                }
            }
        }
        
        int outputIdx = filterID * h * w + row * w + col;
        atomicAdd((unsigned long long *)&result[outputIdx], (unsigned long long)sum);
    }
}

int main(int argc, char **argv)
{
    int h, w, c;
    cin >> h >> w >> c;
    long int *h_mat = new long int[h * w * c];
    for (long int i = 0; i < h * w * c; i++)
    {
        cin >> h_mat[i];
    }

    int cf, r, s, k;
    cin >> cf >> r >> s >> k;
    long int *h_filter = new long int[r * s * c * k];
    for (long int i = 0; i < r * s * c * k; i++)
    {
        cin >> h_filter[i];
    }
    long int *h_ans = new long int[h * w * k];

    /**
     *
     * DO NOT CHANGE ANYTHING ABOVE THIS LINE
     *
     **/

    auto start = std::chrono::high_resolution_clock::now(); // keep it just before the kernel launch

    /****************************************************Start Here***********************************************************/

    // Allocate device memory
    long int *deviceInput, *deviceFilter, *deviceOutput;
    cudaMalloc(&deviceInput, sizeof(long int) * h * w * c);
    cudaMalloc(&deviceFilter, sizeof(long int) * r * s * c * k);
    cudaMalloc(&deviceOutput, sizeof(long int) * h * w * k);

    // Transfer data to device
    cudaMemcpy(deviceInput, h_mat, sizeof(long int) * h * w * c, cudaMemcpyHostToDevice);
    cudaMemcpy(deviceFilter, h_filter, sizeof(long int) * r * s * c * k, cudaMemcpyHostToDevice);
    cudaMemset(deviceOutput, 0, sizeof(long int) * h * w * k);

    // Configure execution parameters
    const int sz = 32;
    dim3 threadBlock(sz, sz);
    dim3 blockGrid((h + sz - 1) / sz, (w + sz - 1) / sz, k);

    // Calculate shared memory size
    size_t sharedMemorySize = sizeof(long int) * r * s * c;

    // Launch kernel
    dkernel<<<blockGrid, threadBlock, sharedMemorySize>>>(deviceInput, deviceFilter, deviceOutput, h, w, c, r, s, k);

    // Wait for kernel completion
    cudaDeviceSynchronize();

    // Transfer results back to host
    cudaMemcpy(h_ans, deviceOutput, sizeof(long int) * h * w * k, cudaMemcpyDeviceToHost);

    /*$$$$$$$$$$$$$$$$$$$$$$$$Make sure your final output from the device is stored in h_ans.$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$*/
    auto end = std::chrono::high_resolution_clock::now(); // keep it just after the kernel launch
    std::chrono::duration<double> elapsed1 = end - start;
    /**
     *
     * DO NOT CHANGE ANYTHING BELOW THIS LINE
     *
     */

    cudaDeviceSynchronize();
    std::ofstream file("cuda.out");
    if (file.is_open())
    {
        for (long int i = 0; i < h * k; i++)
        {
            for (long int j = 0; j < w; j++)
            {
                file << h_ans[i * w + j] << " ";
            }
            file << "\n";
        }
        file.close();
    }
    else
    {
        std::cout << "Unable to open file";
    }

    std::ofstream file2("cuda_timing.out");
    if (file2.is_open())
    {
        file2 << elapsed1.count() << "\n";
        file2.close();
    }
    else
    {
        std::cout << "Unable to open file";
    }

    // Free device memory
    cudaFree(deviceInput);
    cudaFree(deviceFilter);
    cudaFree(deviceOutput);

    // Free host memory
    delete[] h_mat;
    delete[] h_filter;
    delete[] h_ans;

    return 0;
}