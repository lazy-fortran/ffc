! C gets an array, a text and a pointer by value alike, so the interface of a caller can have another one than the procedure
module pointers_by_value
  use, intrinsic :: iso_c_binding
  implicit none
  integer(c_int), target :: kept(3) = [7, 8, 9]
  type, bind(c) :: place
    type(c_ptr) :: first, second
  end type place
contains
  integer(c_int) function sum_at(number, where, factor) bind(c)
    integer(c_int), value :: number, factor
    type(c_ptr), value :: where
    integer(c_int), pointer :: values(:)
    call c_f_pointer(where, values, [number])
    sum_at = factor*sum(values)
  end function sum_at

  integer(c_int) function length_at(before, text, behind) bind(c)
    integer(c_int), value :: before, behind
    type(c_ptr), value :: text
    character(kind=c_char), pointer :: letters(:)
    integer :: k
    call c_f_pointer(text, letters, [100])
    k = 1
    do while (letters(k) /= c_null_char)
      k = k + 1
    end do
    length_at = 10000*before + 100*(k - 1) + behind
  end function length_at

  integer(c_int) function first_letter(text, number) bind(c)
    character(kind=c_char), intent(in) :: text(*)
    integer(c_int), value :: number
    first_letter = iachar(text(number))
  end function first_letter

  subroutine set_place(inout, where, back) bind(c)
    type(c_ptr), value :: inout, where
    type(c_ptr), intent(out) :: back
    integer(c_int), pointer :: value
    back = where
    call c_f_pointer(inout, value)
    value = 11
    where = c_null_ptr                               ! only here
    if (c_associated(where)) value = 12
  end subroutine set_place

  type(c_funptr) function find(number, other) bind(c)
    integer(c_int), value :: number
    type(c_funptr), value :: other
    find = other
    if (number == 1) find = c_funloc(sum_at)
    if (number == 2) find = c_funloc(length_at)
    if (number == 3) find = c_funloc(first_letter)
  end function find
end module pointers_by_value

program pointers_of_c_by_value
  use pointers_by_value
  implicit none
  abstract interface
    integer(c_int) function of_array(number, values, factor) bind(c)
      import :: c_int
      integer(c_int), value :: number, factor
      integer(c_int), intent(in) :: values(*)
    end function of_array
    integer(c_int) function of_text(before, text, behind) bind(c)
      import :: c_int, c_char
      integer(c_int), value :: before, behind
      character(kind=c_char), intent(in) :: text(*)
    end function of_text
    integer(c_int) function of_pointer(text, number) bind(c)
      import :: c_int, c_ptr
      type(c_ptr), value :: text
      integer(c_int), value :: number
    end function of_pointer
  end interface
  procedure(of_array), pointer :: add_up
  procedure(of_text), pointer :: measure
  procedure(of_pointer), pointer :: letter
  character(kind=c_char), target :: word(4) = ['w', 'x', 'y', c_null_char]
  integer(c_int), target :: changed
  type(c_ptr) :: back, where
  type(place) :: both

  call c_f_procpointer(find(1, c_null_funptr), add_up)
  call check(add_up(3, kept, 2), 48)
  call check(add_up(2, [4, 5], 3), 27)
  call c_f_procpointer(find(2, c_null_funptr), measure)
  call check(measure(5, word, 6), 50306)
  call check(measure(7, 'four!'//c_null_char, 8), 70508)
  call c_f_procpointer(find(4, c_funloc(first_letter)), letter)
  call check(letter(c_loc(word), 3), iachar('y'))
  call check(sum_at(3, c_loc(kept), 1), 24)
  where = c_loc(kept)
  call set_place(c_loc(changed), where, back)
  call check(changed, 11)
  if (.not. c_associated(where, c_loc(kept))) error stop 2
  if (.not. c_associated(back, c_loc(kept))) error stop 3
  both = place(c_null_ptr, c_loc(kept(2)))
  call check(sum_at(2, both%second, 1), 17)
  print '(a)', 'passed'
contains
  subroutine check(found, right)
    integer(c_int), intent(in) :: found
    integer, intent(in) :: right
    if (found == right) return
    print *, found, 'instead of', right
    error stop 1
  end subroutine check
end program pointers_of_c_by_value
