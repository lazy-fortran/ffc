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
  call pass_on('here')
  call pass_on()
contains
  subroutine pass_on(text)                           ! an absent text has no address and the length 0
    character(len=4), optional :: text
    call describe('a', text, 7)
  end subroutine pass_on
end program any_arguments
