#include "quadtree.h"
#include <stdlib.h>

/* Creating a new quadtree */
QuadTree *quadtree_create(double x, double y, double size) {
    QuadTree *tree = (QuadTree *)malloc(sizeof(QuadTree));
    tree->x = x;
    tree->y = y;
    tree->size = size;
    tree->root = quadnode_create(x, y, size);
    return tree;
}

/* Creating a new quadnode. Creates a leaf node by default */
QuadNode *quadnode_create(double x, double y, double size) {
    QuadNode *node = (QuadNode *)malloc(sizeof(QuadNode));
    node->x = x;
    node->y = y;
    node->size = size;
    node->total_mass = 0.0;
    node->cm_x = 0.0;
    node->cm_y = 0.0;
    node->ul = NULL;
    node->ur = NULL;
    node->ll = NULL;
    node->lr = NULL;
    node->particle = NULL;
    node->is_leaf = 1;
    return node;
}

/* Recursively freeing quadnodes */
void quadnode_free(QuadNode *node) {
    if (node == NULL)
        return;
    quadnode_free(node->ul);
    quadnode_free(node->ur);
    quadnode_free(node->ll);
    quadnode_free(node->lr);
    free(node);
}

/* Recursively freeing all quadnodes in quadtree */
void quadtree_free(QuadTree *tree) {
    if (tree == NULL)
        return;
    quadnode_free(tree->root);
    free(tree);
}

/* Inserting particle into quadtree */
void quadtree_insert(QuadTree *tree, Particle *particle) {
    quadnode_insert(tree->root, particle);
}

/* Inserting particle into quadnode */
void quadnode_insert(QuadNode *node, Particle *particle) {
    if (node == NULL)
        return; /* Base Case */

    /* If node is empty leaf */
    if (node->is_leaf && node->particle == NULL) {
        node->particle = particle;
        return;
    }

    /* If node contains one particle, then subdivide */
    if (node->is_leaf && node->particle != NULL) {
        Particle *old_particle = node->particle;
        node->particle = NULL;
        node->is_leaf = 0;

        /* Creating children */
        double half_size = node->size / 2.0; /* size of the child cell */
        double quarter = half_size / 2.0;    /* location of the child node */

        /* Assigning location to each quadnode */
        node->ul = quadnode_create(node->x - quarter, node->y + quarter, half_size);
        node->ur = quadnode_create(node->x + quarter, node->y + quarter, half_size);
        node->ll = quadnode_create(node->x - quarter, node->y - quarter, half_size);
        node->lr = quadnode_create(node->x + quarter, node->y - quarter, half_size);

        /* Reinserting old particle */
        quadnode_insert(node, old_particle);
    }

    /* Inserting particle into the appropriate location */
    if (particle->x < node->x) {
        if (particle->y >= node->y) {
            quadnode_insert(node->ul, particle);
        } else {
            quadnode_insert(node->ll, particle);
        }
    } else {
        if (particle->y >= node->y) {
            quadnode_insert(node->ur, particle);
        } else {
            quadnode_insert(node->lr, particle);
        }
    }
}

/* Computing total mass and center of mass for each node */
void quadtree_compute_mass(QuadNode *node) {
    if (node == NULL)
        return; /* Base Case */

    /* Leaf node with a particle */
    if (node->is_leaf && node->particle != NULL) {
        node->total_mass = node->particle->mass;
        node->cm_x = node->particle->x;
        node->cm_y = node->particle->y;
        return;
    }

    /* Internal node - computing from children nodes */
    if (!node->is_leaf) {
        node->total_mass = 0.0;
        node->cm_x = 0.0;
        node->cm_y = 0.0;

        QuadNode *children[4] = {node->ul, node->ur, node->ll, node->lr};
        for (int i = 0; i < 4; i++) {
            if (children[i] != NULL) {
                /* Recursively computing child node's mass and center of mass */
                quadtree_compute_mass(children[i]);
                double m = children[i]->total_mass;
                if (m > 0) {
                    node->cm_x += children[i]->cm_x * m;
                    node->cm_y += children[i]->cm_y * m;
                    node->total_mass += m;
                }
            }
        }

        /* Center of mass */
        if (node->total_mass > 0) {
            node->cm_x /= node->total_mass;
            node->cm_y /= node->total_mass;
        }
    }
}

/* Computing force on particle using Barnes-Hut criterion */
void quadtree_compute_force(QuadNode *node, Particle *particle, double theta) {
    if (node == NULL || node->total_mass == 0.0) {
        return;
    }

    /* Distance to center of mass */
    double dx = node->cm_x - particle->x;
    double dy = node->cm_y - particle->y;
    double dist_sq = dx * dx + dy * dy + SOFTENING * SOFTENING;
    double dist = sqrt(dist_sq);

    /* Checking if the given node is the particle itself */
    if (node->is_leaf && node->particle == particle) {
        return;
    }

    /* Barnes-Hut criterion: s/d < theta */
    if (node->is_leaf || (node->size / dist) < theta) {
        /* Use this node as approximation */
        double inv_dist3 = 1.0 / (dist_sq * dist);
        double force = G * node->total_mass * inv_dist3;
        particle->fx += force * dx;
        particle->fy += force * dy;
    } else {
        /* Recursively compute force from children nodes */
        quadtree_compute_force(node->ul, particle, theta);
        quadtree_compute_force(node->ur, particle, theta);
        quadtree_compute_force(node->ll, particle, theta);
        quadtree_compute_force(node->lr, particle, theta);
    }
}