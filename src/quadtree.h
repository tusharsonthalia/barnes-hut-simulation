#ifndef QUADTREE_H
#define QUADTREE_H

#include <math.h>

#define SOFTENING 0.0001
#define G 1.0

/* 2D Particle structure */
typedef struct {
    double x, y;       /* particle positions (2D) */
    double vx, vy;     /* particle velocities */
    double mass;       /* particle mass */
    double fx, fy;     /* force accumulators */
} Particle;

/* Quadtree node structure */
typedef struct QuadNode {
    /* Bounding box */
    double x, y;       /* center position */
    double size;       /* width/height of the cell */
    
    /* Mass properties */
    double total_mass; /* total mass */
    double cm_x, cm_y; /* center of mass */
    
    /* Tree structure */
    struct QuadNode *ul;  /* upper left child */
    struct QuadNode *ur;  /* upper right child */
    struct QuadNode *ll;  /* lower left child */
    struct QuadNode *lr;  /* lower right child */
    
    /* Particle (for leaf nodes) */
    Particle *particle;
    int is_leaf; /* flag for internal/leaf node */
} QuadNode;

/* Quadtree structure */
typedef struct {
    QuadNode *root;
    double x, y;    /* center */
    double size;    /* total size */
} QuadTree;

/* Function prototypes */
QuadTree* quadtree_create(double x, double y, double size);
void quadtree_free(QuadTree *tree);
void quadnode_free(QuadNode *node);
QuadNode* quadnode_create(double x, double y, double size);
void quadtree_insert(QuadTree *tree, Particle *particle);
void quadnode_insert(QuadNode *node, Particle *particle);
void quadtree_compute_mass(QuadNode *node);
void quadtree_compute_force(QuadNode *node, Particle *particle, double theta);

#endif /* QUADTREE_H */