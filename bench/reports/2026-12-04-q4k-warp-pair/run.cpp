#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

struct Tile {
  int expert, low, high, pad;
};
extern "C" void stock(const char *, const char *, const int *, const int *,
                      const Tile *, float *, float);
extern "C" void warp_pair(const char *, const char *, const int *, const int *, const Tile *, float *, float);
constexpr size_t half_weight = 1024 * (4096 / 256) * 144;
constexpr size_t rows = 8 * 8, outputs = rows * 1024 * sizeof(float);
constexpr size_t packed_offset = rows * sizeof(int) + 296 * sizeof(Tile);
constexpr size_t packed_size = 294912;

void check(cudaError_t result) {
  if (result != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(result));
}
template <class T> T *allocate(size_t bytes) {
  void *ptr = nullptr;
  check(cudaMalloc(&ptr, bytes));
  return static_cast<T *>(ptr);
}

int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  const int rank = std::stoi(argv[1]);
  const std::string capture_dir(argv[2]);
  const std::string mode(argv[3]);
  if ((rank != 0 && rank != 1) || (mode != "check" && mode != "time"))
    return 2;
  auto up = allocate<char>(288 * half_weight),
       gate = allocate<char>(288 * half_weight);
  auto packed = allocate<int>(300000 + 8192),
       destinations = allocate<int>(72 * sizeof(int));
  auto tiles = allocate<Tile>(296 * sizeof(Tile));
  auto output = allocate<float>(outputs);
  std::vector<char> readbuf(half_weight), actual(outputs);
  cudaEvent_t start, finish;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&finish));
  std::ifstream layers("layers.tsv");
  int ordinal, layer, n = 0, bad = 0;
  long long up_offset, gate_offset;
  float limit;
  std::string file;
  while (layers >> ordinal >> layer >> file >> up_offset >> gate_offset >>
         limit) {
    const int fd = open(file.c_str(), O_RDONLY);
    if (fd < 0)
      return 3;
    for (int wave : {3, 9, 19, 32}) {
      const int call = 42 * wave + ordinal;
      char name[64];
      snprintf(name, sizeof(name), "/input-%04d.bin", call);
      std::ifstream stream(capture_dir + name, std::ios::binary);
      std::vector<char> blob((std::istreambuf_iterator<char>(stream)), {});
      if (blob.size() != packed_offset + packed_size + outputs)
        return 3;
      std::array<Tile, 296> spec;
      memcpy(spec.data(), blob.data() + rows * sizeof(int), sizeof(spec));
      std::vector<int> experts;
      for (auto t : spec) {
        if (t.low == t.high)
          continue;
        if (t.expert < 0 || t.expert >= 288)
          return 3;
        if (std::find(experts.begin(), experts.end(), t.expert) ==
            experts.end())
          experts.push_back(t.expert);
      }
      check(cudaMemset(destinations, 0, 72 * sizeof(int)));
      check(cudaMemcpy(destinations, blob.data(), rows * sizeof(int),
                       cudaMemcpyHostToDevice));
      check(
          cudaMemcpy(tiles, spec.data(), sizeof(spec), cudaMemcpyHostToDevice));
      check(cudaMemset(packed, 0, 300000 + 8192));
      check(cudaMemcpy(packed, blob.data() + packed_offset, packed_size,
                       cudaMemcpyHostToDevice));
      auto launch = [&](bool pair=false) {
        (pair?warp_pair:stock)(up, gate, packed, destinations, tiles, output, limit);
      };
      auto equal = [&] {
        check(cudaGetLastError());
        check(
            cudaMemcpy(actual.data(), output, outputs, cudaMemcpyDeviceToHost));
        return memcmp(actual.data(), blob.data() + packed_offset + packed_size,
                      outputs) == 0;
      };
      bool matched = false;
      for (int side : {rank, 1 - rank}) {
        for (int expert : experts) {
          auto upload = [&](char *base, long long offset) {
            const auto start = offset + (2LL * expert + side) * half_weight;
            auto got = pread(fd, readbuf.data(), half_weight, start);
            if (got != static_cast<ssize_t>(half_weight))
              throw std::runtime_error("short weight read");
            check(cudaMemcpy(base + expert * half_weight, readbuf.data(),
                             half_weight, cudaMemcpyHostToDevice));
            if (std::getenv("EXLR8_RESIDENT"))
              posix_fadvise(fd, start, half_weight, POSIX_FADV_DONTNEED);
          };
          upload(up, up_offset);
          upload(gate, gate_offset);
        }
        check(cudaMemset(output, 0xa5, outputs));
        launch();
        matched = equal();
        if (matched)
          break;
      }
      if (!matched) {
        fprintf(stderr, "stock reference mismatch: %d\n", call);
        return 4;
      }
      check(cudaMemset(output,0x5a,outputs));
      launch(true);
      bool pair_ok=equal();
      size_t changed=0;
      for(size_t p=0;p<outputs;p+=4)changed+=memcmp(actual.data()+p,blob.data()+packed_offset+packed_size+p,4)!=0;
      printf("check,%d,%d,65536,%zu\n",call,layer,changed);fflush(stdout);
      if(!pair_ok || changed){if(mode=="time")return 6; n++;bad++;continue;}
      if(mode=="time"){
        for(int rep=0;rep<12;rep++)for(int t=0;t<2;t++){
          int arm=(rep+wave+ordinal+t)&1;
          check(cudaEventRecord(start));launch(arm==1);check(cudaEventRecord(finish));check(cudaEventSynchronize(finish));
          float ms;check(cudaEventElapsedTime(&ms,start,finish));
          printf("timing,%d,%d,%d,%d,%.7f\n",call,layer,rep,arm,ms);
        }
        for(bool pair:{false,true}){check(cudaMemset(output,0x5a,outputs));launch(pair);if(!equal())return 6;}
      }
      n++;
    }
    close(fd);
  }
  return n == 16 && !bad ? 0 : 5;
}
