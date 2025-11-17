// parallel_dynamic.c
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <time.h>

static inline size_t idx(size_t row, size_t col, size_t cols) {
    return row * cols + col;
}

void readMatrixFromFile(const char* filename, double *matrix, int *size) {
    FILE *file = fopen(filename, "r");
    if (!file) {
        perror("Error opening file");
        exit(1);
    }
    if (fscanf(file, "%d", size) != 1) {
        fprintf(stderr, "Failed to read size from %s\n", filename);
        fclose(file);
        exit(1);
    }
    for (int i = 0; i < *size; i++) {
        for (int j = 0; j < *size; j++) {
            if (fscanf(file, "%lf", &matrix[idx(i,j,*size)]) != 1) {
                fprintf(stderr, "Failed to read element %d,%d from %s\n", i, j, filename);
                fclose(file);
                exit(1);
            }
        }
    }
    fclose(file);
}

void zeroPad(const double *matrix, int size, int padWidth, double *paddedMatrix, int paddedSize) {
    for (int i = 0; i < paddedSize; i++) {
        for (int j = 0; j < paddedSize; j++) {
            if (i < padWidth || j < padWidth || i >= size + padWidth || j >= size + padWidth)
                paddedMatrix[idx(i,j,paddedSize)] = 0.0;
            else
                paddedMatrix[idx(i,j,paddedSize)] = matrix[idx(i - padWidth, j - padWidth, size)];
        }
    }
}

void convolve2D(const double *input, const double *kernel, double *output, int inputSize, int kernelSize) {
    int outSize = inputSize - kernelSize + 1;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int y = 0; y < outSize; y++) {
        for (int x = 0; x < outSize; x++) {
            double sum = 0.0;
            for (int i = 0; i < kernelSize; i++) {
                for (int j = 0; j < kernelSize; j++) {
                    sum += input[idx(y + i, x + j, inputSize)] * kernel[idx(i, j, kernelSize)];
                }
            }
            output[idx(y, x, outSize)] = sum;
        }
    }
}

double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

void applySigmoid(double *matrix, int rows, int cols) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < rows * cols; i++) {
        matrix[i] = sigmoid(matrix[i]);
    }
}

void maxPooling(const double *input, double *output, int inputSize, int poolSize, int stride) {
    int outputSize = (inputSize - poolSize) / stride + 1;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int y = 0; y < outputSize; y++) {
        for (int x = 0; x < outputSize; x++) {
            double maxVal = -INFINITY;
            for (int i = 0; i < poolSize; i++) {
                for (int j = 0; j < poolSize; j++) {
                    double val = input[idx(y * stride + i, x * stride + j, inputSize)];
                    if (val > maxVal) maxVal = val;
                }
            }
            output[idx(y,x,outputSize)] = maxVal;
        }
    }
}

int main() {
    int inputSize = 0, kernelSize = 0;

    FILE *fcheck = fopen("large_input.txt","r");
    if (!fcheck) { perror("large_input.txt open"); return 1; }
    if (fscanf(fcheck, "%d", &inputSize) != 1) { fprintf(stderr,"bad input file\n"); fclose(fcheck); return 1; }
    fclose(fcheck);

    fcheck = fopen("kernel1_large.txt","r");
    if (!fcheck) { perror("kernel1_large.txt open"); return 1; }
    if (fscanf(fcheck, "%d", &kernelSize) != 1) { fprintf(stderr,"bad kernel file\n"); fclose(fcheck); return 1; }
    fclose(fcheck);

    double *input = malloc((size_t)inputSize * inputSize * sizeof(double));
    double *kernel1 = malloc((size_t)kernelSize * kernelSize * sizeof(double));
    double *kernel2 = malloc((size_t)kernelSize * kernelSize * sizeof(double));
    double *kernel3 = malloc((size_t)kernelSize * kernelSize * sizeof(double));
    if (!input || !kernel1 || !kernel2 || !kernel3) { fprintf(stderr,"malloc failed\n"); return 1; }

    readMatrixFromFile("large_input.txt", input, &inputSize);
    readMatrixFromFile("kernel1_large.txt", kernel1, &kernelSize);
    readMatrixFromFile("kernel2_large.txt", kernel2, &kernelSize);
    readMatrixFromFile("kernel3_large.txt", kernel3, &kernelSize);

    struct timespec start, end;
    if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) perror("clock_gettime - start");

    int paddedSize = inputSize + kernelSize - 1;
    double *paddedInput = malloc((size_t)paddedSize * paddedSize * sizeof(double));
    int convSize = paddedSize - kernelSize + 1;
    double *conv1 = malloc((size_t)convSize * convSize * sizeof(double));
    double *conv2 = malloc((size_t)convSize * convSize * sizeof(double));
    double *conv3 = malloc((size_t)convSize * convSize * sizeof(double));
    int outputSize = inputSize / 2;
    double *pooled1 = malloc((size_t)outputSize * outputSize * sizeof(double));
    double *pooled2 = malloc((size_t)outputSize * outputSize * sizeof(double));
    double *pooled3 = malloc((size_t)outputSize * outputSize * sizeof(double));

    if (!paddedInput || !conv1 || !conv2 || !conv3 || !pooled1 || !pooled2 || !pooled3) {
        fprintf(stderr,"malloc intermediate failed\n");
        return 1;
    }

    zeroPad(input, inputSize, kernelSize/2, paddedInput, paddedSize);

    convolve2D(paddedInput, kernel1, conv1, paddedSize, kernelSize);
    convolve2D(paddedInput, kernel2, conv2, paddedSize, kernelSize);
    convolve2D(paddedInput, kernel3, conv3, paddedSize, kernelSize);

    applySigmoid(conv1, convSize, convSize);
    applySigmoid(conv2, convSize, convSize);
    applySigmoid(conv3, convSize, convSize);

    maxPooling(conv1, pooled1, convSize, 2, 2);
    maxPooling(conv2, pooled2, convSize, 2, 2);
    maxPooling(conv3, pooled3, convSize, 2, 2);

    FILE *file = fopen("output.txt","w");
    if (!file) { perror("output.txt open"); return 1; }

    fprintf(file, "Max Pooled Result:\n[");
    for (int i = 0; i < outputSize; i++) {
        fprintf(file, "[");
        for (int j = 0; j < outputSize; j++) {
            fprintf(file, "%.8e", pooled1[idx(i,j,outputSize)]);
            if (j < outputSize-1) fprintf(file," ");
        }
        fprintf(file, "]");
        if (i < outputSize-1) fprintf(file,"\n ");
    }
    fprintf(file, "]\n\n[");

    for (int i = 0; i < outputSize; i++) {
        fprintf(file, "[");
        for (int j = 0; j < outputSize; j++) {
            fprintf(file, "%.8e", pooled2[idx(i,j,outputSize)]);
            if (j < outputSize-1) fprintf(file," ");
        }
        fprintf(file, "]");
        if (i < outputSize-1) fprintf(file,"\n ");
    }
    fprintf(file, "]\n\n[");

    for (int i = 0; i < outputSize; i++) {
        fprintf(file, "[");
        for (int j = 0; j < outputSize; j++) {
            fprintf(file, "%.8e", pooled3[idx(i,j,outputSize)]);
            if (j < outputSize-1) fprintf(file," ");
        }
        fprintf(file, "]");
        if (i < outputSize-1) fprintf(file,"\n ");
    }
    fprintf(file, "]]\n");

    if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) perror("clock_gettime - end");
    else {
        double elapsed = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec)/1e9;
        fprintf(file, "\nExecution time (wall): %.6f seconds\n", elapsed);
        printf("Execution time (wall): %.6f seconds\n", elapsed);
    }

    fclose(file);

    free(input); free(kernel1); free(kernel2); free(kernel3);
    free(paddedInput); free(conv1); free(conv2); free(conv3);
    free(pooled1); free(pooled2); free(pooled3);

    return 0;
}
