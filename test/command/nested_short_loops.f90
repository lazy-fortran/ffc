! Five short loops in each other are written out. The modulus in the innermost one is calculated behind the calls that give its
! number and not in front of the loops
module amplitudes
    use, intrinsic :: iso_fortran_env, only: dp => real64
    implicit none
    complex(dp), parameter :: zero = (0.0_dp, 0.0_dp), one = (1.0_dp, 0.0_dp)
    real(dp), parameter :: metric(0:3) = [1.0_dp, -1.0_dp, -1.0_dp, -1.0_dp]
    type :: vector
        real(dp) :: c(0:3) = 0
    end type vector
contains

    pure function from_space(m, p) result(v)
        real(dp), intent(in) :: m, p(3)
        type(vector) :: v
        v%c(1:3) = p
    end function from_space
    pure real(dp) function product_of(a, b)
        type(vector), intent(in) :: a, b
        product_of = sum(metric*a%c*b%c)
    end function product_of
    pure function matrix(mu) result(g)
        integer, intent(in) :: mu
        complex(dp) :: g(4, 4), sigma(2, 2)
        g = zero
        sigma = part(mu)
        g(1:2, 3:4) = sigma
        g(3:4, 1:2) = -sigma
    end function matrix
    pure function part(i) result(sigma)
        integer, intent(in) :: i
        complex(dp) :: sigma(2, 2)
        sigma = zero
        select case (i)
        case (3)
            sigma(1, 1) = one
        end select
    end function part
    pure function slash(a) result(g)
        complex(dp), intent(in) :: a(0:3)
        complex(dp) :: g(4, 4)
        integer :: mu
        g = zero
        do mu = 0, 3
            g = g + metric(mu)*a(mu)*matrix(mu)
        end do
    end function slash
    pure function small_matrix(p) result(s)
        real(dp), intent(in) :: p(3)
        complex(dp) :: s(2, 2)
        s = p(1)*part(1) + p(2)*part(2) + p(3)*part(3)
    end function small_matrix
    pure function state(m, p, s) result(u)
        real(dp), intent(in) :: m
        type(vector), intent(in) :: p
        integer, intent(in) :: s
        complex(dp) :: u(4), chi(2)
        chi = zero
        chi(s) = one
        u(1:2) = chi
        u(3:4) = matmul(small_matrix(p%c(1:3)), chi)/(p%c(0) + m)
    end function state
    pure function bar(psi) result(b)
        complex(dp), intent(in) :: psi(4)
        complex(dp) :: b(4)
        b = conjg(psi)
    end function bar
    pure function current(a, b) result(j)
        complex(dp), intent(in) :: a(4), b(4)
        complex(dp) :: j(0:3)
        integer :: mu
        do mu = 0, 3
            j(mu) = dot_product(conjg(bar(a)), matmul(matrix(mu), b))
        end do
    end function current
    pure complex(dp) function contract(a, b)
        complex(dp), intent(in) :: a(0:3), b(0:3)
        contract = sum(metric*a*b)
    end function contract
    pure function directions(k) result(eps)
        type(vector), intent(in) :: k
        complex(dp) :: eps(0:3, 2)
        real(dp) :: n(3), e1(3), e2(3), trial(3)
        n = k%c(1:3)/norm2(k%c(1:3))
        if (abs(n(1)) > 0.9_dp) trial = [0.0_dp, 1.0_dp, 0.0_dp]
        e1 = trial - dot_product(trial, n)*n
        e2 = [n(2)*e1(3) - n(3)*e1(2), n(3)*e1(1) - n(1)*e1(3), n(1)*e1(2) - n(2)*e1(1)]
        eps = zero
        eps(1:3, 2) = e2
    end function directions
    pure function middle(m, q) result(sprop)
        real(dp), intent(in) :: m
        type(vector), intent(in) :: q
        complex(dp) :: sprop(4, 4)
        sprop = slash(cmplx(q%c, 0.0_dp, dp))
    end function middle
    pure function sub(a, b) result(c)
        type(vector), intent(in) :: a, b
        type(vector) :: c
        c%c = a%c - b%c
    end function sub
    pure function add(a, b) result(c)
        type(vector), intent(in) :: a, b
        type(vector) :: c
    end function add
    pure complex(dp) function channel(m, a, ua, b, ub, c, uc, d, ud, k, eps)
        real(dp), intent(in) :: m
        type(vector), intent(in) :: a, b, c, d, k
        complex(dp), intent(in) :: ua(4), ub(4), uc(4), ud(4), eps(0:3)
        complex(dp) :: j2(0:3), e1(0:3), op(4, 4)
        integer :: mu
        type(vector) :: q
        j2 = current(ud, ub)
        do mu = 0, 3
            op = matmul(matrix(mu), matmul(middle(m, sub(a, k)), slash(eps))) + matmul(slash(eps), &
                matmul(middle(m, add(c, k)), matrix(mu)))
            e1(mu) = dot_product(conjg(bar(uc)), matmul(op, ua))
        end do
        q = sub(b, d)
        channel = contract(e1, j2)/product_of(q, q)
    end function channel
    pure complex(dp) function difference_of_both(m, p1, u1, p2, u2, p3, u3, p4, u4, k, eps)
        real(dp), intent(in) :: m
        type(vector), intent(in) :: p1, p2, p3, p4, k
        complex(dp), intent(in) :: u1(4), u2(4), u3(4), u4(4), eps(0:3)
        difference_of_both = channel(m, p1, u1, p2, u2, p3, u3, p4, u4, k, eps) - channel(m, p1, u1, p2, &
                u2, p4, u4, p3, u3, k, eps)
    end function difference_of_both
    pure real(dp) function sum_over_states(m, p1, p2, p3, p4, k) result(total)
        real(dp), intent(in) :: m
        type(vector), intent(in) :: p1, p2, p3, p4, k
        complex(dp) :: eps(0:3, 2), u1(4), u2(4), u3(4), u4(4)
        integer :: s1, s2, s3, s4, l
        eps = directions(k)
        total = 0
        do s1 = 1, 2
            u1 = state(m, p1, s1)
            do s2 = 1, 2
                u2 = state(m, p2, s2)
                do s3 = 1, 2
                    u3 = state(m, p3, s3)
                    do s4 = 1, 2
                        u4 = state(m, p4, s4)
                        do l = 1, 2
                            total = total + abs(difference_of_both(m, p1, u1, p2, u2, p3, u3, p4, u4, k, &
                conjg(eps(:, l))))**2
                        end do
                    end do
                end do
            end do
        end do
    end function sum_over_states
end module amplitudes
module sums
    use, intrinsic :: iso_fortran_env, only: dp => real64
    use amplitudes, only: vector, from_space, sum_over_states
    implicit none
contains
    real(dp) function first_sum(s, omega, n) result(total)
        real(dp), intent(in) :: s, omega
        integer, intent(in) :: n
        real(dp) :: x(8), p, ck
        integer :: j, a, b
        type(vector) :: p1, p2, p3, p4, k
        x = 0.3_dp
        p = sqrt(s/4 - 1)
        p1 = from_space(1.0_dp, [0.0_dp, 0.0_dp, p])
        p2 = from_space(1.0_dp, [0.0_dp, 0.0_dp, -p])
        do j = 1, n
            ck = x(j)
            k%c = [omega, omega*sqrt(max(0.0_dp, 1 - ck**2)), 0.0_dp, omega*ck]
            do a = 1, n
                do b = 1, n
                    p4%c = p1%c + p2%c - k%c - p3%c
                    total = sum_over_states(1.0_dp, p1, p2, p3, p4, k)
                    return
                end do
            end do
        end do
    end function first_sum
end module

program nested_short_loops
    use, intrinsic :: iso_fortran_env, only: dp => real64
    use sums, only: first_sum
    implicit none
    real(dp) :: total
    total = first_sum(2.04_dp**2, 0.01_dp, 2)
    print '(es10.3)', total
end program nested_short_loops
