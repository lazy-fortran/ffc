program p
  implicit none
  external :: wait_for_clock
  call wait_for_clock(1)
end program p
