module operations
  type :: s
    integer, allocatable :: i
    integer :: j
  end type
contains
  pure integer function sub(a, b)
    integer, intent(in) :: a, b
    sub = 2*a - b
  end function
  pure integer function subv(a, b)
    integer, value :: a, b
    subv = 2*a - b
  end function
  pure function cc(a, b) result(r)
    character(4), intent(in) :: a, b
    character(4) :: r
    integer :: i
    do i = 1, len(a)
      r(i:i) = max(a(i:i), b(len(b)+1-i:len(b)+1-i))
    end do
  end function
  pure function tt(a, b) result(r)
    type(s), intent(in) :: a, b
    type(s) :: r
    r%i = 2*a%i - b%i
    r%j = a%j + b%j
  end function
  pure complex function zz(a, b)
    complex, intent(in) :: a, b
    zz = a*b + 1
  end function
  pure real(16) function qq(a, b)
    real(16), intent(in) :: a, b
    qq = a/2 + b
  end function
  pure logical function ll(a, b)
    logical, intent(in) :: a, b
    ll = a .neqv. b
  end function
end module operations
program reductions_with_operations
  use operations
  integer :: a(2,3) = reshape([1,2,3,4,5,6],[2,3]), i, k
  character(4) :: c(2,2) = reshape(['abcd','xyza','bbbb','zaza'],[2,2])
  type(s) :: t(2,2), u(2), one
  type(s), allocatable :: v(:)
  k = 3
  print *, reduce(a, sub), reduce(a, sub, dim=1), reduce(a, sub, dim=2), reduce(a, subv)
  print *, reduce(a, sub, mask=a > 2), reduce(a, sub, 2, a > 2, identity=-7), reduce(a, sub, mask=a > 9, identity=k)
  print *, reduce(c, cc), '|', reduce(c, cc, dim=1), '|', reduce(c, cc, dim=2, mask=c > 'c', identity='none')
  do i = 1, 4
    t(1 + mod(i,2), 1 + i/3) = s(i, 10*i)
  end do
  one = reduce(t, tt)
  print *, one%i, one%j
  u = reduce(t, tt, dim=2)
  print *, u(1)%i, u(2)%i, u%j
  v = reduce(t, tt, 1)
  print *, v(1)%i, v(2)%i, v%j
  print *, reduce([(1.,2.),(3.,4.)], zz), reduce(real(a,16), qq, dim=1), reduce([.true.,.true.,.true.], ll)

  print *, reduce(a(2:1:-1,:) + 1, inner)
contains
  pure integer function inner(a, b)
    integer, intent(in) :: a, b
    inner = a + k*b
  end function
end program reductions_with_operations
