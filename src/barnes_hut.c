#include "quadtree.h"
#include "timer.h"
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Function prototypes */
void ran_init_2d(Particle *particles, int n);
Particle *copy_particles(Particle *particles, int n);
void compute_forces_bruteforce(Particle *particles, int n);
void compute_forces_quadtree(Particle *particles, int n, double theta);
void advance_bodies(Particle *particles, int n, double dt);
void write_particles_json(FILE *fp, Particle *particles, int n, int iter,
                                                    const char *method);

/* Initialize particles with random positions and velocities in 2D */
void ran_init_2d(Particle *particles, int n) {
    for (int i = 0; i < n; i++) {
        /* Setting particle's location in the [-1, 1] box with uniform probability
         */
        particles[i].x = -1.0 + 2.0 * ((double)rand() / RAND_MAX);
        particles[i].y = -1.0 + 2.0 * ((double)rand() / RAND_MAX);

        /* Setting same mass and velocities for all particles */
        particles[i].vx = 0.0;
        particles[i].vy = 0.0;
        particles[i].mass = 1.0;
        particles[i].fx = 0.0;
        particles[i].fy = 0.0;
    }
}

/* Creating a copy of particles for brute force approach */
Particle *copy_particles(Particle *particles, int n) {
    Particle *particles_copy = (Particle *)malloc(n * sizeof(Particle));
    for (int i = 0; i < n; i++) {
        particles_copy[i] = particles[i];
    }
    return particles_copy;
}

/* Brute force O(N^2) computation for benchmarking */
void compute_forces_bruteforce(Particle *particles, int n) {
/* Parallelize outer loop — each thread accumulates forces for its own particle
 */
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n; i++) {
        /* Resetting the force of each particle to 0 */
        particles[i].fx = 0.0;
        particles[i].fy = 0.0;
        for (int j = 0; j < n; j++) {
            if (i != j) { /* Skipping the effect of the particle on itself */
                double dx = particles[j].x - particles[i].x;
                double dy = particles[j].y - particles[i].y;
                double dist_sq = dx * dx + dy * dy + SOFTENING * SOFTENING;
                double dist = sqrt(dist_sq);
                double inv_dist3 = 1.0 / (dist_sq * dist);
                double force = G * particles[j].mass * inv_dist3;

                particles[i].fx += force * dx;
                particles[i].fy += force * dy;
            }
        }
    }
}

/* Helper function for Barnes-Hut O(N.log(N)) computation */
void compute_forces_quadtree(Particle *particles, int n, double theta) {
    /* Bounding Box for the Quadtree */
    double min_x = particles[0].x, max_x = particles[0].x;
    double min_y = particles[0].y, max_y = particles[0].y;
    for (int i = 1; i < n; i++) {
        if (particles[i].x < min_x)
            min_x = particles[i].x;
        if (particles[i].x > max_x)
            max_x = particles[i].x;
        if (particles[i].y < min_y)
            min_y = particles[i].y;
        if (particles[i].y > max_y)
            max_y = particles[i].y;
    }

    /* Center location of the Quadtree */
    double center_x = (min_x + max_x) / 2.0;
    double center_y = (min_y + max_y) / 2.0;
    double size = fmax(max_x - min_x, max_y - min_y) *
                                1.1; /* Adding a margin to the bounding box for particles on the
                                                boundary */

    /* Building quadtree */
    QuadTree *tree = quadtree_create(center_x, center_y, size);
    for (int i = 0; i < n; i++) {
        quadtree_insert(tree, &particles[i]);
    }

    /* Computing mass summary */
    quadtree_compute_mass(tree->root);

/* Parallelize force computation — tree traversal is read-only, each particle
 * writes to its own forces */
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n; i++) {
        particles[i].fx = 0.0;
        particles[i].fy = 0.0;
        quadtree_compute_force(tree->root, &particles[i], theta);
    }

    /* Freeing Quadtree */
    quadtree_free(tree);
}

/* Advancing particles using computed forces */
void advance_bodies(Particle *particles, int n, double dt) {
#pragma omp parallel for
    for (int i = 0; i < n; i++) {
        /* Updating velocity */
        particles[i].vx += particles[i].fx * dt;
        particles[i].vy += particles[i].fy * dt;

        /* Updating position */
        particles[i].x += particles[i].vx * dt;
        particles[i].y += particles[i].vy * dt;
    }
}

/* Writing particle states to JSON file */
void write_particles_json(FILE *fp, Particle *particles, int n, int iter,
                                                    const char *method) {
    if (iter == 0) {
        fprintf(fp, "{\n");
        fprintf(fp, "  \"method\": \"%s\",\n", method);
        fprintf(fp, "  \"iterations\": [\n");
    }

    if (iter > 0) {
        fprintf(fp, ",\n");
    }

    fprintf(fp, "    {\n");
    fprintf(fp, "      \"iteration\": %d,\n", iter);
    fprintf(fp, "      \"particles\": [\n");

    for (int i = 0; i < n; i++) {
        fprintf(fp, "        {");
        fprintf(fp, "\"id\": %d, ", i);
        fprintf(fp, "\"x\": %.6f, ", particles[i].x);
        fprintf(fp, "\"y\": %.6f, ", particles[i].y);
        fprintf(fp, "\"vx\": %.6f, ", particles[i].vx);
        fprintf(fp, "\"vy\": %.6f, ", particles[i].vy);
        fprintf(fp, "\"fx\": %.6f, ", particles[i].fx);
        fprintf(fp, "\"fy\": %.6f, ", particles[i].fy);
        fprintf(fp, "\"mass\": %.6f", particles[i].mass);
        fprintf(fp, "}");
        if (i < n - 1) {
            fprintf(fp, ",");
        }
        fprintf(fp, "\n");
    }

    fprintf(fp, "      ]\n");
    fprintf(fp, "    }");
}

int main(int argc, char **argv) {
    /* Default Values for running the simulation */
    int nBodies = 1000;
    int nIters = 200;
    double theta = 0.5;
    int use_bruteforce = 0; /* 0 = Barnes-Hut only, 1 = Both methods */

    if (argc > 1)
        nBodies = atoi(argv[1]);
    if (argc > 2)
        nIters = atoi(argv[2]);
    if (argc > 3)
        theta = atof(argv[3]);
    if (argc > 4)
        use_bruteforce = atoi(argv[4]);

    double dt = 0.0001; /* default timestep value */

    printf("===========================================\n");
    printf("2D Barnes-Hut N-Particle Simulation\n");
    printf("===========================================\n");
    printf("Bodies: %d\n", nBodies);
    printf("Iterations: %d\n", nIters);
    printf("Theta: %.2f\n", theta);
    printf("Threads: %d\n", omp_get_max_threads());
    printf("Method: %s\n", use_bruteforce ? "Comparison with Brute Force O(N^2)"
                                                                                : "Barnes-Hut O(N log N)");
    printf("===========================================\n");

    /* Allocating and initializing particles */
    Particle *particles = (Particle *)malloc(nBodies * sizeof(Particle));
    srand(42);
    ran_init_2d(particles, nBodies);

    /*  Creating a copy of the particles with the same initialization
            for accuracy checking with Brute force method */
    Particle *particles_copy = NULL;
    if (use_bruteforce) {
        particles_copy = copy_particles(particles, nBodies);
    }

    /* Opening output files */
    char filename_barnes[256];
    snprintf(filename_barnes, sizeof(filename_barnes),
                     "output/barnes_hut_output_nBodies_%d_iter_%d_theta_%.2f.json",
                     nBodies, nIters, theta);
    char filename_brute[256];
    snprintf(filename_brute, sizeof(filename_brute),
                     "output/brute_force_output_nBodies_%d_iter_%d_theta_%.2f.json",
                     nBodies, nIters, theta);

    FILE *fp_barnes = fopen(filename_barnes, "w");
    if (!fp_barnes) {
        fprintf(stderr,
                        "Error: could not open %s (does output/ directory exist?)\n",
                        filename_barnes);
        free(particles);
        return 1;
    }
    FILE *fp_brute = NULL;
    if (use_bruteforce) {
        fp_brute = fopen(filename_brute, "w");
    }

    /* Timing Simulations */
    double totalTime_brute_force = 0.0;
    double totalTime_barnes_hut = 0.0;

    /* Main simulation loop */
    for (int iter = 0; iter <= nIters; iter++) {
        /* Writing initial state (iter 0) and updated states */
        write_particles_json(fp_barnes, particles, nBodies, iter, "barnes_hut");
        if (use_bruteforce) {
            write_particles_json(fp_brute, particles_copy, nBodies, iter,
                                                     "brute_force");
        }

        /* Using Brute Force Simulation */
        if (use_bruteforce) {
            StartTimer();
            /* Computing forces of the particles using the Brute Force Method */
            compute_forces_bruteforce(particles_copy, nBodies);
            /* Advance particles */
            advance_bodies(particles_copy, nBodies, dt);
            double tElapsed_brute_force = GetTimer() / 1000.0;
            totalTime_brute_force += tElapsed_brute_force;
        }

        StartTimer();
        /* Barnes-Hut method */
        compute_forces_quadtree(particles, nBodies, theta);
        /* Advance particles */
        advance_bodies(particles, nBodies, dt);
        double tElapsed_barnes_hut = GetTimer() / 1000.0;
        totalTime_barnes_hut += tElapsed_barnes_hut;

        if (iter % 50 == 0) {
            printf("Iteration %d/%d\n", iter, nIters);
        }
    }

    /* Closing JSON files */
    fprintf(fp_barnes, "\n  ]\n}\n");
    fclose(fp_barnes);
    if (use_bruteforce) {
        fprintf(fp_brute, "\n  ]\n}\n");
        fclose(fp_brute);
    }

    printf("\nSimulation complete!\n");
    printf("Barnes-Hut Time: %.3f secs\n", totalTime_barnes_hut);
    if (use_bruteforce) {
        printf("Brute Force Time: %.3f secs\n", totalTime_brute_force);
    }
    printf("\nOutput files created:\n");
    printf("  - %s\n", filename_barnes);
    if (use_bruteforce) {
        printf("  - %s\n", filename_brute);
    }

    /* Freeing particles memory */
    free(particles);
    if (particles_copy)
        free(particles_copy);

    return 0;
}
