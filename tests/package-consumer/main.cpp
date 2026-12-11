#include <rvlabs/memory/memory.hpp>

int main() {
    rvlabs::memory::Memory memory(16);
    memory.write32(4, 0x12345678U);
    return memory.read32(4) == 0x12345678U ? 0 : 1;
}
