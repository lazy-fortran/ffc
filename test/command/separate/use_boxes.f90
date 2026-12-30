program use_boxes
  use boxes
  implicit none
  class(box), allocatable :: object, other
  call make_box(object)
  allocate (box :: other)
  print *, is_box(object), is_box(other), is_box(1), same_type_as(object, other)
end program use_boxes
