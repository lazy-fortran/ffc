program s
  implicit none
  integer :: a(2,3), i, b(3,2), v(6)
  character(len=2) :: t(4) = ['ab','cd','ef','gh']
  real(8) :: r(3)
  logical :: m(2,3)
  type :: p
    integer :: i
    real :: x
  end type
  type(p) :: q(4), w(2,2)
  a = reshape([(i,i=1,6)], [2,3])
  print *, a
  b = reshape(a, [3,2], order=[2,1])
  print *, b
  print *, reshape([1,2], [2,3], pad=[7,8,9])
  print *, transpose(a)
  a = transpose(b)
  print *, a
  print *, spread([1,2,3], 1, 2), spread([1,2,3], 2, 2), spread(5, 1, 3)
  m = a > 2
  print *, pack(a, m), pack(a, m, [0,0,0,0,0,0,-1,-2]), pack(a,.true.)
  print *, unpack([10,20,30,40,50,60], m, a), unpack([10,20,30,40,50,60], m, 0)
  print *, cshift(a, 1), cshift(a, 1, 2), cshift(a, [1,-1], dim=2), cshift(t, -1)
  print *, eoshift(a, 1, 99), eoshift(a, -1, dim=2), eoshift(t, 2), eoshift(a, [1,2], [7,8], 2)
  r = cshift([1d0,2d0,3d0], 2)
  print *, r
  q = [(p(i, i*0.5), i=1,4)]
  w = reshape(q, [2,2])
  print *, w(2,1)%i, w(1,2)%x
  print *, size(reshape(v, [0,3])), shape(reshape(a(:,::2), [4])), a(2:1:-1,::2)
  v(::2) = pack(a(1,:), [.true.,.true.,.true.])
  print *, v(1:5:2), is_contiguous(a), is_contiguous(a(:,::2))
  print *, sum(reshape([1.,2.,3.,4.],[2,2]), dim=1), matmul(reshape([1.,2.,3.,4.],[2,2]), reshape([1.,2.,3.,4.],[2,2]))
end
