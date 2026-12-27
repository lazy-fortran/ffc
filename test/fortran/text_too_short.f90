! A procedure whose argument became longer than the text of its caller stops instead of changing what stands behind it.
! gfortran does the same with -fcheck=all
subroutine set_config(message, note)
  implicit none
  character(len=1024), intent(out) :: message
  character(len=8), intent(in), optional :: note
  message = 'ok'
  if (present(note)) message = note
end subroutine set_config

program text_too_short
  implicit none
  interface
    subroutine set_config(message, note)
      character(len=1024), intent(out) :: message
      character(len=8), intent(in), optional :: note
    end subroutine set_config
  end interface
  character(len=:), allocatable :: text
  allocate (character(len=2000) :: text)
  call set_config(text)
  print *, trim(text)
  call set_config(text, 'longer than needed')
  print *, trim(text)
  deallocate (text)
  allocate (character(len=256) :: text)
  call set_config(text)
  print *, 'never here'
end program text_too_short
