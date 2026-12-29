program unknown_module_call
  use module_not_supplied, only: run
  implicit none
  call run()
end program unknown_module_call
