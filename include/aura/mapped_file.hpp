#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace aura {

// Memory-mapped file. The mapping is private (copy-on-write), so writes through
// mutable_data() never reach the file.
class MappedFile {
public:
    static std::shared_ptr<MappedFile> open(const std::string& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const std::byte* data() const noexcept { return static_cast<const std::byte*>(addr_); }
    std::byte* mutable_data() noexcept { return static_cast<std::byte*>(addr_); }
    std::size_t size() const noexcept { return size_; }
    const std::string& path() const noexcept { return path_; }

    // Access-pattern hints for the kernel (madvise).
    void advise_random() const noexcept;
    void advise_sequential() const noexcept;

private:
    MappedFile(std::string path, void* addr, std::size_t size);
    std::string path_;
    void* addr_;
    std::size_t size_;
};

// Either a view into a mapped file or an owned std::vector.
// Growing a mapped array copies it into owned memory first.
template <typename T>
class MappedOrOwned {
public:
    void attach(T* external, std::size_t n) {
        owned_ = std::vector<T>();
        external_ = external;
        size_ = n;
    }
    T* data() noexcept { return external_ != nullptr ? external_ : owned_.data(); }
    const T* data() const noexcept { return external_ != nullptr ? external_ : owned_.data(); }
    std::size_t size() const noexcept { return size_; }
    std::size_t capacity() const noexcept {
        return external_ != nullptr ? size_ : owned_.capacity();
    }
    bool is_mapped() const noexcept { return external_ != nullptr; }

    void resize(std::size_t n, const T& fill) {
        materialize();
        owned_.resize(n, fill);
        size_ = n;
    }
    void reserve(std::size_t n) {
        materialize();
        owned_.reserve(n);
    }

private:
    void materialize() {
        if (external_ != nullptr) {
            owned_.assign(external_, external_ + size_);
            external_ = nullptr;
        }
    }
    std::vector<T> owned_;
    T* external_ = nullptr;
    std::size_t size_ = 0;
};

}  // namespace aura
