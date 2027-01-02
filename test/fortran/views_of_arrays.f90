! reshape and transpose read the elements where they stand, unless the statement changes them
module views_of_arrays_m
  implicit none
  integer, parameter :: d = kind(1d0)
  type :: grid
    real(d), allocatable :: u(:, :), v(:)
    real(d) :: fixed(6) = [1, 2, 3, 4, 5, 6]
  end type grid
contains
  function twice(x) result(y)
    real(d), intent(in) :: x(:)
    real(d) :: y(size(x))
    y = 2*x
  end function twice

  function odd_ones(x) result(y)
    real(d), intent(in), target :: x(:)
    real(d), pointer :: y(:)
    y => x(1::2)
  end function odd_ones

  subroutine change_both(a, b)
    real(d), intent(in) :: a(2, 3)
    real(d), intent(inout) :: b(6)
    b = 0
    print '(a, 6f6.1)', 'argument', a
  end subroutine change_both

  subroutine rows(n, x, y)
    integer, intent(in) :: n
    real(d), intent(in) :: x(:, :)
    real(d), intent(out) :: y(n, *)
    y(:, 1:size(x)/n) = reshape(x, [n, size(x)/n])
  end subroutine rows

  subroutine overlap(p, q)
    real(d), pointer, intent(in) :: p(:, :), q(:)
    p = reshape(q, shape(p))
  end subroutine overlap
end module views_of_arrays_m

program views_of_arrays
  use views_of_arrays_m
  implicit none
  type(grid) :: g
  real(d) :: a(2, 3), b(6), c(3, 2), e(4, 4), f(2, 2), s
  real(d), target :: t(8)
  real(d), pointer :: p(:, :), q(:)
  real(d), allocatable :: w(:), m(:, :)
  complex(d) :: z(2, 2), zz(4)
  integer :: i, n, k(4), none
  logical :: mask(2, 3)
  real(d) :: shared(6), other(3, 2)
  equivalence (shared, other)
  b = [(i, i=1, 6)]
  a = reshape(b, [2, 3])
  print '(a, 6f6.1)', 'plain', a(1, :), a(2, :)
  a = a + 10*reshape(b, [2, 3]) - transpose(reshape(b, [3, 2]))
  print '(a, 6f6.1)', 'sum', a
  b = reshape(transpose(a), [6])
  print '(a, 6f6.1)', 'transposed', b
  b = b + reshape(transpose(reshape(b, [2, 3])), [6])
  print '(a, 6f6.1)', 'itself', b
  c = reshape(b(6:1:-1), [3, 2])
  print '(a, 6f6.1)', 'backwards', c
  e = reshape([(real(i, d), i=1, 16)], [4, 4])
  f = reshape(e(2:3, 2:4:2), [2, 2])
  print '(a, 4f6.1)', 'section', f
  f = reshape(e(:, 3), shape(f))
  print '(a, 4f6.1)', 'column', f
  f = reshape(e(2, :), [2, 2])
  print '(a, 4f6.1)', 'row', f
  w = reshape(e(1:2, :) - transpose(e(:, 3:4)), [8])
  print '(a, 8f6.1)', 'new', w
  w = reshape(w, [4])
  print '(a, i0, 8f6.1)', 'shorter ', size(w), w
  m = reshape(w, [2, 2])
  print '(a, 2i2, 8f6.1)', 'matrix', shape(m), m
  m = matmul(reshape(w, [2, 2]), transpose(m))
  print '(a, 8f7.1)', 'product', m
  m = matmul(transpose(m), reshape(twice(w), [2, 2]))
  print '(a, 8f9.1)', 'product', m
  w = matmul(reshape(w, [2, 2]), w(1:2))
  print '(a, 8f9.1)', 'onto itself', w
  s = sum(reshape(b, [2, 3])*a) + dot_product(reshape(a, [6]), b)
  print '(a, f9.1)', 'scalar', s
  print '(a, 3f7.1)', 'columns', sum(reshape(b, [2, 3]), dim=1)
  print '(a, 2i3)', 'place', maxloc(transpose(reshape(b, [2, 3])))
  w = reshape(odd_ones(e(:, 1)), [2])
  print '(a, 8f6.1)', 'pointer', w
  b = [(i, i=1, 6)]
  call change_both(reshape(b, [2, 3]), b)
  print '(a, 6f6.1)', 'after', b
  n = 3
  call rows(n, a, c)
  print '(a, 6f6.1)', 'rows', c
  call rows(n, e(1:3, 1:4:3), c)
  print '(a, 6f6.1)', 'rows', c
  t = [(i, i=1, 8)]
  p(1:2, 1:2) => t(2:5)
  q => t(4:1:-1)
  call overlap(p, q)
  print '(a, 8f6.1)', 'overlap', t
  shared = [(i, i=1, 6)]
  other = transpose(reshape(shared, [2, 3]))
  print '(a, 8f6.1)', 'shared', shared
  allocate (g%u(2, 3), g%v(6))
  g%v = [(i, i=1, 6)]
  g%u = reshape(g%v, [2, 3])
  g%v = reshape(g%u(:, 3:1:-1), [6])
  print '(a, 6f6.1)', 'parts', g%v
  g%u = reshape(g%fixed, [2, 3])
  print '(a, 6f6.1)', 'parts', g%u
  zz = [(cmplx(i, -i, d), i=1, 4)]
  z = conjg(reshape(zz, [2, 2]))
  print '(a, 8f6.1)', 'complex', z
  f = reshape(zz%im, [2, 2])
  print '(a, 8f6.1)', 'complex part', f
  mask = reshape([.true., .false., .true., .true., .false., .true.], [2, 3])
  where (mask)
    a = reshape(b, [2, 3])
  elsewhere
    a = -transpose(reshape(b, [3, 2]))
  end where
  print '(a, 6f6.1)', 'where', a
  k = reshape(reshape([1, 2, 3, 4], [2, 2]), [4])
  print '(a, 4i3)', 'twice', k
  none = -2
  print '(a, 2i3)', 'negative', shape(reshape(b, [none, 3]))
  print '(a, i3)', 'none', count(reshape(mask, [6]))
end program views_of_arrays
