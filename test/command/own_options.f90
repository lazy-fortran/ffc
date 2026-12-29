! Translated with -fno-realloc-lhs -fno-automatic -fcheck=bounds, which do not count in the file that calls it
module own_options
  implicit none
contains
  subroutine count_calls(n)
    integer, intent(out) :: n
    integer :: calls
    logical :: is_known
    if (.not. is_known) calls = 0
    is_known = .true.
    calls = calls + 1
    n = calls
  end subroutine count_calls
  subroutine copy_part(a, b)
    integer, intent(inout), allocatable :: a(:)
    integer, intent(in) :: b(:)
    a = b
  end subroutine copy_part
end module own_options
