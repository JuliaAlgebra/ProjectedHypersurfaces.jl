# LU factorization with partial pivoting for the small systems of the fibre computations.
#
# For matrices of this size, the overhead of a LAPACK call is several times the cost of the
# arithmetic. Larger matrices are passed on to LAPACK.

const _SMALL_LU_SIZE = 16

# Factorize `A` in place, recording the row swaps in `ipiv`. Returns `false` if singular.
function _lu_factorize!(A::Matrix{ComplexF64}, ipiv)
    n = size(A, 1)
    if n > _SMALL_LU_SIZE
        _, _, info = LinearAlgebra.LAPACK.getrf!(A, ipiv)
        return info == 0
    end
    @inbounds for k = 1:n
        pivot, largest = k, abs(real(A[k, k])) + abs(imag(A[k, k]))
        for i = (k+1):n
            size_i = abs(real(A[i, k])) + abs(imag(A[i, k]))
            size_i > largest && ((pivot, largest) = (i, size_i))
        end
        ipiv[k] = pivot
        iszero(largest) && return false
        if pivot != k
            for j = 1:n
                A[k, j], A[pivot, j] = A[pivot, j], A[k, j]
            end
        end
        d = inv(A[k, k])
        for i = (k+1):n
            A[i, k] *= d
        end
        for j = (k+1):n
            a = A[k, j]
            for i = (k+1):n
                A[i, j] -= A[i, k] * a
            end
        end
    end
    true
end

# Overwrite `B` with the solution of `A X = B`, given the factorization of `A`.
function _lu_solve!(LU::Matrix{ComplexF64}, ipiv, B::VecOrMat{ComplexF64})
    n = size(LU, 1)
    n > _SMALL_LU_SIZE && return LinearAlgebra.LAPACK.getrs!('N', LU, ipiv, B)
    @inbounds for c = 1:size(B, 2)
        for k = 1:n
            p = ipiv[k]
            p != k && ((B[k, c], B[p, c]) = (B[p, c], B[k, c]))
        end
        for k = 1:n, i = (k+1):n
            B[i, c] -= LU[i, k] * B[k, c]
        end
        for k = n:-1:1
            B[k, c] /= LU[k, k]
            for i = 1:(k-1)
                B[i, c] -= LU[i, k] * B[k, c]
            end
        end
    end
    B
end

# Overwrite `b` with the solution of `transpose(A) x = b`, given the factorization of `A`.
function _lu_solve_transpose!(LU::Matrix{ComplexF64}, ipiv, b::Vector{ComplexF64})
    n = size(LU, 1)
    n > _SMALL_LU_SIZE && return LinearAlgebra.LAPACK.getrs!('T', LU, ipiv, b)
    @inbounds begin
        for k = 1:n
            s = b[k]
            for i = 1:(k-1)
                s -= LU[i, k] * b[i]
            end
            b[k] = s / LU[k, k]
        end
        for k = n:-1:1
            s = b[k]
            for i = (k+1):n
                s -= LU[i, k] * b[i]
            end
            b[k] = s
        end
        for k = n:-1:1
            p = ipiv[k]
            p != k && ((b[k], b[p]) = (b[p], b[k]))
        end
    end
    b
end
