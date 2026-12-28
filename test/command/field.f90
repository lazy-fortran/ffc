module field
  implicit none
contains
  subroutine evaluate(k)                             ! calls an external procedure with the name of a module of the program
    integer, intent(out) :: k
    call spline(k)
  end subroutine evaluate
end module field
