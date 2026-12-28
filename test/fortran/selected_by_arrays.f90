!$fo language(gnu)
! Subscripts that are arrays with subscripts that are arrays, and associate with them
subroutine nested()
  integer :: irow(2), idx(2)
  real :: df(3)
  idx = [2, 1]
  irow = [3, 1]
  df = [4.0, 8.0, 12.0]
  df(irow(idx)) = df(irow(idx))/2.0
  print *, df
end subroutine nested

subroutine associated()
  integer :: irow(2), idx(2)
  real :: d(3)
  idx = [2, 1]; irow = [3, 1]; d = [4., 8., 12.]
  associate (r => irow(idx))
    print *, r
    d(r) = d(r)/2
  end associate
  print *, d
  associate (r => irow(idx(2:2)))
    d(r) = d(r)/2
  end associate
  print *, d
end subroutine associated

subroutine bounds()
  integer :: a(-1:1) = [1, 2, 3]
  type t
    integer :: v(0:2) = [4, 5, 6]
  end type
  type(t) :: s(0:1)
  type(t), parameter :: p = t([7, 8, 9])
  integer, parameter :: c(0:2) = [1, 2, 3]
  associate (x => a, y => (a), z => a + 1, w => c, q => s(0)%v, r => p%v, u => s, o => s(1:1))
    print *, lbound(x), lbound(y), lbound(z), lbound(w), lbound(q), lbound(u), lbound(o)
    print *, x, y, z, w, q, r, o(1)%v
  end associate
end subroutine bounds

subroutine constructor()
  associate (c => [0.5, 0.25])
    print *, c(2)
    print *, c
  end associate
end subroutine constructor

subroutine size_only()
  integer :: a(2) = [3, 1], b(2) = [2, 1]
  associate (r => a(b))
    print *, size(r)
    print *, r
  end associate
end subroutine size_only

program test
  call nested()
  call associated()
  call bounds()
  call constructor()
  call size_only()
end program test
