! Products of real and complex numbers, also in matmul and dot_product, and of numbers with only an imaginary part. The arrays belong to
! a structure that is a target: their descriptors stay as they are while the loops store
module mixed_products
  implicit none
  type t
    complex(8), allocatable :: q(:,:), k1(:,:), tmp(:,:)
    real(8), allocatable :: m(:,:)
    complex(8), allocatable :: fa(:,:,:)
    integer :: n = 0
  end type
contains
  subroutine step(s, dt)
    type(t), intent(inout), target :: s
    real(8), intent(in) :: dt
    s%tmp = s%q + dt/2*s%k1
  end subroutine
  subroutine mat(a, b, c)
    real(8), intent(in) :: a(:,:)
    complex(8), intent(in) :: b(:,:)
    complex(8), intent(out) :: c(:,:)
    c = matmul(a, b)
  end subroutine
  subroutine grid(s, u, j, t1)
    type(t), intent(inout) :: s
    complex(8), intent(in) :: u(:,:)
    integer, intent(in) :: j, t1
    integer :: i
    associate (f => s%fa(:,:,t1))
    do i = 1, size(u, 1)
      f(modulo(i*3, s%n) + 1, j) = (0,1)*s%m(i,j)*u(i,j) + (0,1)*u(i,j)
    end do
    end associate
  end subroutine
end module
program real_and_complex
  use mixed_products
  type(t) :: s
  complex(8) :: b(5,3), c(4,3), d(4,3), x
  real(8) :: a(4,5), r1(5,2), r2(4,5)
  integer :: i, j, l
  do j = 1, 5; do i = 1, 4; a(i,j) = i + 10*j*(-1)**i; end do; end do
  do j = 1, 3; do i = 1, 5; b(i,j) = cmplx(i, j*i - 3, 8); end do; end do
  call mat(a, b, c)
  do j = 1, 3; do i = 1, 4; x = 0; do l = 1, 5; x = x + a(i,l)*b(l,j); end do; d(i,j) = x; end do; end do
  print *, maxval(abs(c - d)), sum(c)
  c = transpose(matmul(transpose(b), transpose(a)))
  print *, maxval(abs(c - d))
  print *, sum(matmul(b, transpose(b))), dot_product(a(1,1:3), b(:3,1)), dot_product(b(:3,1), a(1,1:3))
  print *, dot_product(b(:3,1), b(:3,2))
  s%n = 7
  allocate (s%q(5,3), s%k1(5,3), s%tmp(5,3), s%m(5,3), s%fa(7,3,2))
  s%q = b; s%k1 = 2*b; s%m = 0.5d0; s%fa = 0
  call step(s, 3d0)
  print *, sum(s%tmp), sum(b)*4
  do j = 1, 3; call grid(s, b, j, 2); end do
  print *, sum(s%fa(:,:,2)), sum(b)*(0,1.5)
  x = (2d0,3d0)
  print *, x + 1, 1 - x, x - 1, (0,1) - x, (0,1) + x, x - (0,1), 2 - (0,1)
  print *, (0,1)*2*(0,1)*x, (1,0)*(0,2) - 3*(0,1), -(0,1)*x, x*(0,-2)/2d0
  x = (1d0,-0d0)                                    ! the exact zero of a real number decides the sign of a zero
  print *, sign(1d0, aimag(a(1,1) + x)), sign(1d0, aimag(x + a(1,1))), sign(1d0, aimag(a(1,1) - conjg(x)))
  print *, sign(1d0, aimag(x - a(1,1)))
end program real_and_complex
