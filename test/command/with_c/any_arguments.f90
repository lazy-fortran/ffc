! One procedure of C gets texts and numbers. The length of a text follows all arguments, and only if there is one
program any_arguments
  implicit none
  external :: describe
  integer :: n
  character(len=7) :: text
  n = 5
  text = 'letters'
  call describe('t', text, 3)
  call describe('i', n, 4)
  call describe('t', text(2:3), 5)
  call describe('i', [6, 7], 6)
end program any_arguments
