!$fo language(gnu) structures(dec) formats(old)
! Specifiers and names of DEC: carriagecontrol=, share=, readonly, bbits, 8e
program dec_transfers
  implicit none
  character(len=*), parameter :: name = 'dec_transfers.txt'
  character(len=9), parameter :: way(3) = ['none     ', 'list     ', 'fortran  ']
  character(len=20) :: word
  integer :: i, status
  integer(1) :: small
  integer(2) :: short
  logical :: is_there
  real :: x
  do i = 1, 3
    call write_lines(trim(way(i)))
    call show_bytes()
  end do
  open (7, file=name, action='read', readonly, shared)
  inquire (7, action=word)
  print *, word
  inquire (7, share=word)
  print *, word
  inquire (7, carriagecontrol=word)
  print *, word
  inquire (7, convert=word)
  print *, word
  close (7)
  open (7, file=name, noshared)
  inquire (7, share=word)
  print *, word
  close (7)
  open (7, file=name, share='denynone', convert='big_endian', form='unformatted')
  inquire (7, share=word)
  print *, word
  inquire (7, convert=word)
  print *, word
  close (7)
  word = 'write'
  open (7, file=name, action=word, readonly, iostat=status)
  print *, status /= 0
  open (7, file=name, status='old')
  close (7, status='delete')
  inquire (file=name, exist=is_there)
  print *, is_there
  word = '8e 25d'
  read (word, *) x
  print *, x, 8e + 48e, 1.5d
  small = bbits(121_1, 2, 3)
  short = iishftc(357_2, 3, 6)
  call imvbits(357_2, 6, 3, short, 1)
  print *, small, short, bbtest(5_1, 2_1), jiand(12, 10), kmod(17_8, 5_8), inot(5_2), babs(-3_1), floati(4_2)
  print *, lgamma(4.5)
contains
  subroutine write_lines(control)
    character(len=*), intent(in) :: control
    open (7, file=name, action='write', carriagecontrol=control)
    write (7, '(a)') '+over', '-minus', '0two', '1page', '$ask', achar(0)//'zero', ' plain'
    write (7, '(a)', advance='no') ' in '
    write (7, '(a)') 'parts'
    close (7)
  end subroutine write_lines
  subroutine show_bytes()
    integer :: size, i
    character(len=1) :: byte
    open (7, file=name, access='stream', form='unformatted')
    inquire (7, size=size)
    do i = 1, size
      read (7) byte
      write (*, '(i4)', advance='no') ichar(byte)
    end do
    print *
    close (7)
  end subroutine show_bytes
end program dec_transfers
