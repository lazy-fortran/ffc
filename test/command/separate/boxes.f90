! Two object files with the same table and the same first value of a type, and nothing else in their data
module boxes
  implicit none
  type :: box
    integer :: width = 0
  end type box
contains
  logical function is_box(object)
    class(*), intent(in) :: object
    select type (object)
    type is (box)
      is_box = object%width == 0
    class default
      is_box = .false.
    end select
  end function is_box
  subroutine make_box(object)
    class(box), allocatable, intent(out) :: object
    allocate (object)
  end subroutine make_box
end module boxes
