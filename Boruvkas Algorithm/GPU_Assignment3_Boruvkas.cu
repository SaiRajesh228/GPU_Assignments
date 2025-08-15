#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <string.h>
#include <climits>

#define MOD 1000000007
#define CEIL_DIV(a, b) ((a + b - 1) / b)

struct Edge {
    int src;
    int dest;
    int weight;
    int typeCode;
    int finalWeight;
};

__device__ int find(int u, int* parent) {
    int root = u;
    while (parent[root] != root) {
        root = parent[root];
    }
    while (parent[u] != root) {
        int next = parent[u];
        parent[u] = root;
        u = next;
    }
    return root;
}

__global__ void initializeParent(int* parent, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) parent[idx] = idx;
}

__global__ void adjustWeights(Edge* edges, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    
    long long w = edges[idx].weight;
    switch(edges[idx].typeCode) {
        case 1: w = (w * 2) % MOD; break;
        case 2: w = (w * 5) % MOD; break;
        case 3: w = (w * 3) % MOD; break;
    }
    edges[idx].finalWeight = (w < 0) ? w + MOD : (int)w;
}

__global__ void findCheapestEdges(Edge* edges, int n, int* parent, unsigned long long* cheapest) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    Edge e = edges[idx];
    int u = find(e.src, parent);
    int v = find(e.dest, parent);
    
    if (u != v) {
        unsigned long long packU = ((unsigned long long)e.finalWeight << 32) | v;
        atomicMin(&cheapest[u], packU);
        unsigned long long packV = ((unsigned long long)e.finalWeight << 32) | u;
        atomicMin(&cheapest[v], packV);
    }
}

__global__ void mergeComponents(int* parent, unsigned long long* cheapest, int n, unsigned long long* mstWeight) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n || cheapest[idx] == ULLONG_MAX) return;

    int weight = cheapest[idx] >> 32;
    int dest = cheapest[idx] & 0xFFFFFFFF;
    
    int root1 = find(idx, parent);
    int root2 = find(dest, parent);
    
    if (root1 != root2) {
        int old = (root1 < root2) ? root2 : root1;
        int new_root = (root1 < root2) ? root1 : root2;
        
        if (atomicCAS(&parent[old], old, new_root) == old) {
            atomicAdd(mstWeight, weight % MOD);
        }
    }
    cheapest[idx] = ULLONG_MAX;
}

__global__ void countComponents(int* parent, int n, int* count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && parent[idx] == idx) {
        atomicAdd(count, 1);
    }
}

int main() {
    auto start = std::chrono::high_resolution_clock::now();
    
    int numVertices, numEdges;
    std::cin >> numVertices >> numEdges;
    numVertices = std::max(1, numVertices);
    numEdges = std::max(0, numEdges);

    Edge* h_edges = new Edge[numEdges];
    for (int i = 0; i < numEdges; i++) {
        char type[10];
        std::cin >> h_edges[i].src >> h_edges[i].dest >> h_edges[i].weight >> type;
        h_edges[i].src = std::max(0, std::min(numVertices-1, h_edges[i].src));
        h_edges[i].dest = std::max(0, std::min(numVertices-1, h_edges[i].dest));
        
        if (strcmp(type, "green") == 0) h_edges[i].typeCode = 1;
        else if (strcmp(type, "traffic") == 0) h_edges[i].typeCode = 2;
        else if (strcmp(type, "dept") == 0) h_edges[i].typeCode = 3;
        else h_edges[i].typeCode = 0;
    }

    Edge* d_edges;
    int* d_parent;
    unsigned long long* d_cheapest;
    unsigned long long* d_mstWeight;
    int* d_components;

    cudaMalloc(&d_edges, numEdges * sizeof(Edge));
    cudaMalloc(&d_parent, numVertices * sizeof(int));
    cudaMalloc(&d_cheapest, numVertices * sizeof(unsigned long long));
    cudaMalloc(&d_mstWeight, sizeof(unsigned long long));
    cudaMalloc(&d_components, sizeof(int));

    cudaMemcpy(d_edges, h_edges, numEdges * sizeof(Edge), cudaMemcpyHostToDevice);

    int blockSize = 256;
    int gridSize = CEIL_DIV(numVertices, blockSize);
    initializeParent<<<gridSize, blockSize>>>(d_parent, numVertices);
    cudaDeviceSynchronize();

    adjustWeights<<<CEIL_DIV(numEdges, blockSize), blockSize>>>(d_edges, numEdges);
    cudaDeviceSynchronize();

    cudaMemset(d_mstWeight, 0, sizeof(unsigned long long));
    
    int components = numVertices;
    const int maxIterations = 2 * (int)log2(numVertices) + 1;
    int iteration = 0;
    
    while (components > 1 && iteration < maxIterations) {
        iteration++;
        
        cudaMemset(d_cheapest, 0xFF, numVertices * sizeof(unsigned long long));
        
        findCheapestEdges<<<CEIL_DIV(numEdges, blockSize), blockSize>>>(
            d_edges, numEdges, d_parent, d_cheapest
        );
        cudaDeviceSynchronize();
        
        mergeComponents<<<gridSize, blockSize>>>(d_parent, d_cheapest, numVertices, d_mstWeight);
        cudaDeviceSynchronize();
        
        cudaMemset(d_components, 0, sizeof(int));
        countComponents<<<gridSize, blockSize>>>(d_parent, numVertices, d_components);
        cudaMemcpy(&components, d_components, sizeof(int), cudaMemcpyDeviceToHost);
    }

    unsigned long long total;
    cudaMemcpy(&total, d_mstWeight, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    
    std::ofstream("cuda.out") << total % MOD << std::endl;
    std::ofstream("cuda_timing.out") << std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - start).count();

    delete[] h_edges;
    cudaFree(d_edges);
    cudaFree(d_parent);
    cudaFree(d_cheapest);
    cudaFree(d_mstWeight);
    cudaFree(d_components);

    return 0;
}