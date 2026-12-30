!$fo language(gnu)
! Case values longer than the text, transfer as constant, real bounds of a section
program unusual_choices
  implicit none
  integer, parameter :: one = 1
  integer :: i, list(transfer(3, one)), chosen
  character(len=1) :: letters(6) = ['E', 'f', 'g', 'h', ' ', 'Q']
  real :: top = 2.0
  do i = 1, 6
    print *, letters(i), choice(letters(i)), choice_in_order(letters(i))
  end do
  chosen = transfer(.true., one)
  select case (chosen)
  case (transfer(.true., one))
    print *, 'true', size(list)
  case (transfer(.false., one))
    print *, 'false'
  end select
  list = [4, 5, 6]
  print *, list(top:top + 1)
contains
  integer function choice(c)
    character(len=1), intent(in) :: c
    select case (c)
    case ('E', 'e')
      choice = 1
    case ('f':'h  ')
      choice = 2
    case ('')
      choice = 3
    case default
      choice = 4
    end select
  end function choice
  integer function choice_in_order(c)
    character(len=1), intent(in) :: c
    select case (c)
    case ('ea':'fz')
      choice_in_order = 1
    case ('gd')
      choice_in_order = 2
    case default
      choice_in_order = 3
    end select
  end function choice_in_order
end program unusual_choices
