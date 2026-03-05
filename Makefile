CC = gcc-15
CFLAGS = -O3 -Wall -std=c11 -Isrc -fopenmp
LDFLAGS = -lm -fopenmp

SRC_DIR = src
OBJS = $(SRC_DIR)/barnes_hut.o $(SRC_DIR)/timer.o $(SRC_DIR)/quadtree.o
TARGET = barnes_hut

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS)

$(SRC_DIR)/barnes_hut.o: $(SRC_DIR)/barnes_hut.c $(SRC_DIR)/timer.h $(SRC_DIR)/quadtree.h
	$(CC) $(CFLAGS) -c $< -o $@

$(SRC_DIR)/quadtree.o: $(SRC_DIR)/quadtree.c $(SRC_DIR)/quadtree.h
	$(CC) $(CFLAGS) -c $< -o $@

$(SRC_DIR)/timer.o: $(SRC_DIR)/timer.c $(SRC_DIR)/timer.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(TARGET) $(OBJS)

.PHONY: all clean
