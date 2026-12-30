!$fo language(gnu)
! Forms that few programs use: typed loops in data, integers of 16 bytes in select case, automatic arrays that are local
module rare_forms_parts
  use iso_c_binding, only: c_int
  implicit none
  type base
    integer :: number = 0
  end type base
  type, extends(base) :: child
    real :: value = 0
  end type child
  abstract interface
    integer(c_int) function whole(i) bind(c)
      import :: c_int
      integer(c_int), value :: i
    end function whole
  end interface
  integer :: table(6)
  data (table(k), integer(8) :: k = 1, 5, 2) /1, 3, 5/, (table(2*k), integer :: k = 1, 3) /2, 4, 6/
contains
  integer(c_int) function twice(i) bind(c)
    integer(c_int), value :: i
    twice = 2*i
  end function twice
  integer(c_int) function thrice(i) bind(c)
    integer(c_int), value :: i
    thrice = 3*i
  end function thrice

  function chosen(i) result(name)
    integer(16), intent(in) :: i
    character(len=6) :: name
    select case (i)
    case (:-1_16)
      name = 'below'
    case (2_16**100)
      name = 'power'
    case (3_16:2_16**70)
      name = 'middle'
    case default
      name = 'other'
    end select
  end function chosen

  subroutine use_locals(n, sums)
    integer, intent(in) :: n
    integer, intent(out) :: sums(n)
    integer :: own(n), i
    own = -1
    do concurrent (i = 1:n) local(own)
      own = i
      own(1) = own(1) + 100
      sums(i) = sum(own)
    end do
    if (any(own /= -1)) print *, 'changed'
  end subroutine use_locals

  subroutine jump(i)
    integer, intent(in) :: i
    integer :: place
    assign 20 to place
    if (i == 1) assign 10 to place
    go to place (10, 20)
10  print *, 'ten'
    return
20  print *, 'twenty'
  end subroutine jump

  function made(number) result(new)
    integer, intent(in) :: number
    class(base), allocatable :: new
    new = child(number, 2.5)
  end function made
end module rare_forms_parts

program rare_forms
  use rare_forms_parts
  implicit none
  procedure(whole), pointer :: first, second
  procedure(whole), pointer :: kept
  class(base), allocatable :: one, two
  integer :: sums(4), i
  real(8) :: large = 1.0e25_8
  print *, table
  print *, chosen(-5_16), chosen(2_16**100), chosen(2_16**69), chosen(2_16**101), chosen(1_16)
  call use_locals(4, sums)
  print *, sums
  call jump(1)
  call jump(2)
  first => twice
  second => thrice
  kept => first
  first => second
  print *, kept(5), first(5), second(5)
  allocate (one, source=made(7))
  two = one
  select type (two)
  type is (child)
    print *, two%number, two%value
  end select
  print *, nint(large, 16), floor(-large - 0.5_8, 16), ceiling(large, 16)
  do i = 1, 3
    select case (transfer(1.0/i, i))
    case (transfer(1.0/3.0, 1))
      print *, 'third'
    case (:0, transfer(1.0, 1))
      print *, 'one'
    case default
      print *, 'half'
    end select
  end do
  print '(5i3)', (i, i = 1, int(5.9))
end program rare_forms
