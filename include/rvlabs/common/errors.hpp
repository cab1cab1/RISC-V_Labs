#pragma once

#include <stdexcept>
#include <string>

namespace rvlabs {

enum class ErrorCode {
    InvalidConfiguration,
    InvalidInstruction,
    IllegalOperation,
    MemoryAccessViolation,
    MemoryAlignmentError,
    OutOfBounds,
    SimulationError
};

class Error : public std::runtime_error {
public:
    Error(ErrorCode code, const std::string& message)
        : std::runtime_error(message), code_(code) {}

    [[nodiscard]]
    ErrorCode code() const noexcept {
        return code_;
    }

private:
    ErrorCode code_;
};

class DecodeError : public Error {
public:
    explicit DecodeError(const std::string& message)
        : Error(ErrorCode::InvalidInstruction, message) {}
};

class MemoryError : public Error {
public:
    MemoryError(ErrorCode code, const std::string& message)
        : Error(code, message) {}
};

} // namespace rvlabs
