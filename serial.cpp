#include <iostream>
#include <cmath>
#include <time.h>
#include <iomanip>

using namespace std;

int M, N;
double h_1, h_2;
double w[801][1201];
double w_old[801][1201];
double B[801][1201];
double D[801][1201];
double r[801][1201];
double z[801][1201];
double p[801][1201];
double A_p[801][1201];
double multiply_time = 0;
double dot_time = 0;

double timer() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1000000000.0;
}

bool inside(double x, double y) {
    return x * x + y * y < 4 &&
           x * x + (fabs(y) - 2) * (fabs(y) - 2) > 1;
}

void multiply() {
    double start = timer();
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            A_p[i][j] = D[i][j] * p[i][j]
                     - (p[i - 1][j] + p[i + 1][j]) / (h_1 * h_1)
                     - (p[i][j - 1] + p[i][j + 1]) / (h_2 * h_2);
        }
    }
    multiply_time += timer() - start;
}

double dot(double u[][1201], double v[][1201]) {
    double start = timer();
    double sum = 0;
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            sum += u[i][j] * v[i][j];
        }
    }
    dot_time += timer() - start;
    return sum * h_1 * h_2;
}

int main() {
    double total_start = timer();
    cin >> M >> N;

    double A_1 = -3, B_1 = 3, A_2 = -3, B_2 = 3;
    h_1 = (B_1 - A_1) / M;
    h_2 = (B_2 - A_2) / N;
    double h = h_1;
    if (h_2 > h_1) { // 
        h = h_2;
    }
    double epsilon = h * h;
    double delta = 1e-8;
    double grid_start = timer();

    for (int i = 1; i < M; ++i) 
        for (int j = 1; j < N; ++j) {
            double x_i = A_1 + i * h_1;
            double y_j = A_2 + j * h_2;
            double count = 0;
            int n = 20;
            double x_left = x_i - h_1 / 2;
            double y_top = y_j + h_2 / 2;
            for (int i_small = 0; i_small < n; ++i_small) {
                for (int j_small = 0; j_small < n; ++j_small) {
                    double x = x_left + (i_small + 0.5) * h_1 / n;
                    double y = y_top - (j_small + 0.5) * h_2 / n;
                    if (inside(x, y)) ++count;
                }
            }
            double F_i_j = count / (n * n);
            double Q_i_j = (1 - F_i_j) / (epsilon * epsilon);
            D[i][j] = 2 / (h_1 * h_1) + 2 / (h_2 * h_2) + Q_i_j;
            B[i][j] = F_i_j + Q_i_j * sin(x_i + y_j);
            if (i == 1) B[i][j] += sin(A_1 + y_j) / (h_1 * h_1);
            if (i == M - 1) B[i][j] += sin(B_1 + y_j) / (h_1 * h_1);
            if (j == 1) B[i][j] += sin(x_i + A_2) / (h_2 * h_2);
            if (j == N - 1) B[i][j] += sin(x_i + B_2) / (h_2 * h_2);
        }



    double start = timer();
    double grid_time = start - grid_start;
    for (int i = 1; i < M; ++i) 
        for (int j = 1; j < N; ++j) {
            r[i][j] = B[i][j];
            z[i][j] = r[i][j] / D[i][j];
            p[i][j] = z[i][j];
        }

    double vectors_time = timer() - start;
    double update_time = 0;
    double direction_time = 0;
    double rollback_time = 0;
    double restart_time = 0;
    double rz = dot(r, z);
    double norm_delta_w = 0;  
    int iterations = 0;
    double J = 0; 
    bool success = rz == 0;

    while (!success && iterations < (M - 1) * (N - 1)) {
        multiply();
        double alpha = rz / dot(A_p, p);
        double norm_delta_w_old = norm_delta_w;
        norm_delta_w = 0;
        double J_new = 0;
        double step = timer();
        for (int i = 1; i < M; i++) 
            for (int j = 1; j < N; j++) {
                w_old[i][j] = w[i][j];
                double delta_w_i_j = alpha * p[i][j];
                w[i][j] += delta_w_i_j;
                r[i][j] -= alpha * A_p[i][j];
                z[i][j] = r[i][j]/D[i][j];
                norm_delta_w += delta_w_i_j * delta_w_i_j;
                J_new += (B[i][j] + r[i][j]) * w[i][j];
            }
    
        update_time += timer() - step;
        norm_delta_w = sqrt(norm_delta_w * h_1 * h_2);
        iterations++;
        J_new = -0.5 * h_1 * h_2 * J_new;
        if (J_new > J + 1e-12 * (1 + fabs(J))) {
            step = timer();
            for (int i = 1; i < M; i++) {
                for (int j = 1; j < N; j++) {
                    w[i][j] = w_old[i][j];
                    p[i][j] = w[i][j];
                }
            }
            rollback_time += timer() - step;
            multiply();
            step = timer();
            J = 0;
            for (int i = 1; i < M; ++i) {
                for (int j = 1; j < N; ++j) {
                    r[i][j] = B[i][j] - A_p[i][j];
                    z[i][j] = r[i][j] / D[i][j];
                    p[i][j] = z[i][j];
                    J += (B[i][j] + r[i][j]) * w[i][j];
                }
            }
            restart_time += timer() - step;
            J = -0.5 * h_1 * h_2 * J;
            rz = dot(r, z);
            norm_delta_w = norm_delta_w_old;
            success = rz == 0;
            continue;
        }
        J = J_new;
        double rz_new = dot(r, z);
        success = norm_delta_w < delta || rz_new == 0;
        if (success) break;
        double beta = rz_new / rz;
        step = timer();
        for (int i = 1; i < M; ++i) 
            for (int j = 1; j < N; ++j) {
                p[i][j] = z[i][j] + beta * p[i][j];
            }
        direction_time += timer() - step;
        rz = rz_new;
    }

    double end = timer();


    
    double seconds = end - start;
    cout << setprecision(10);
    cout << "Iterations: " << iterations << '\n';
    cout << "Time: " << seconds << '\n';
    cout.flush();
    double finish = timer();
    cout << "Total time: " << finish - total_start << '\n';
    cout << "Initialization time: " << start - total_start << '\n';
    cout << "Finalization time: " << finish - end << '\n';
    cout << "Grid coefficients: " << grid_time << '\n';
    cout << "Initial vectors: " << vectors_time << '\n';
    cout << "Multiply: " << multiply_time << '\n';
    cout << "Dot: " << dot_time << '\n';
    cout << "Update: " << update_time << '\n';
    cout << "Direction: " << direction_time << '\n';
    cout << "Rollback: " << rollback_time << '\n';
    cout << "Restart: " << restart_time << '\n';

    if (success) 
        return 0;
    
    return 1;
}
