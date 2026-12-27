module machine
  implicit none
  interface
    subroutine wait_for_clock()
    end subroutine wait_for_clock
  end interface
end module machine
program p
  use machine, only: wait_for_clock
  implicit none
  call wait_for_clock()
end program p
