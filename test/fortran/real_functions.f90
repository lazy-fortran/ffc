! Reals to integers, signs, powers and constants as data. Results that every correct library rounds alike
program real_functions
 use, intrinsic :: iso_fortran_env
 implicit none
 real(real64)::x(9),p(9); real::y(9); integer::i,n; integer(int64)::b
 x=[-2.5d0,-1.5d0,-0.5d0,-0.3d0,0d0,0.49999999999999994d0,0.5d0,2.5d0,1d15+0.5d0]
 p=[2d0,-3d0,0.1d0,-0.1d0,1d0,3d-320,7d0,-7d0,1.1d0]; y=real(x)
 print '(9i17)',nint(x,int64),floor(x,int64),ceiling(x,int64)
 print '(9i11)',nint(y(1:8)),floor(y(1:8)),ceiling(y(1:8))
 print '(9f20.4)',aint(x),anint(x),aint(y),anint(y)
 print '(9es24.16)',mod(x,p),modulo(x,p),mod(y,real(p)+1),mod(1d300,p)
 print *,sign(1d0,-0d0),sign(2.0,-3.0),sign(-4,5),sign(4_int64,-1_int64),dsign(1d0,-2d0)
 do i=-4,5
  n=i
  if(n>=0) print *,3**n,(-2)**n,2_int64**(n*10)
  print *,1.5d0**n,(-1.5)**n,(-1)**n,1**n,2.0**(-10),2d0**(-1022)
 end do
 print '(4f9.5)', exp(1.0), log(2.0), sin(1.0), cos(1.0), exp(1d0), log(2d0), sin(1d0), cos(1d0), &
   dexp(-1d0), alog(3.0), dsin(2d0), 2.0**0.5
 print '(3f12.6)', exp(x(1:3)), y(1:3)**2.0, abs(x(1:2))**p(1:2), 1.5d0**(-2.5d0)
 print *, amod(5.0, 3.0), float(3), dabs(-1d0), dsqrt(4d0), sign(3, -1), idnint(2.5d0)
 call show_constants()
contains
 subroutine show_constants()
  integer, parameter :: a(3) = [integer :: 1, 2, -3]
  real(real64), parameter :: b(0:3) = [real(real64) :: 1, 0.1, 0.1d0, 2d0**(-3)]
  real, parameter :: c(2) = [real(real64) :: 0.1d0, 2]
  complex :: e(2) = [complex :: (1, 2), 3]
  character(len=3) :: f(2) = [character(len=2) :: 'abc', 'd']
  integer :: h(2) = [integer :: 2.5, 3]
  integer, parameter :: g(2, 2) = 7, k(-1:5) = [a, 9, a]
  real(real64) :: m(5) = [b, real(4, real64)]
  character(*), parameter :: t = 'ab'//('c''d'//"")//'e'
  character(4) :: u = 'xy'//'z', v(2) = ['12'//'34', 'abcd']
  print *, a, b, c, e, f, h, g, k, m, t, len(t), u, '|', v
 end subroutine show_constants
end program real_functions
