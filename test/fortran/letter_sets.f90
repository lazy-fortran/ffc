! scan and verify of a single letter with a set that is known to the compiler: all 256 letters, sets with blanks and quotes, names
! of sets, a set that is declared longer or shorter than its text. The same set in a variable gives the numbers to compare with
program letter_sets
  implicit none
  character(len=*), parameter :: name = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789'
  character(len=*), parameter :: other = name
  character(len=6), parameter :: longer = '+-', ends = char(0)//char(255)//char(127)//char(128)
  character(len=2), parameter :: shorter = '012345'
  character(len=:), allocatable :: set
  character(len=256) :: text
  character(len=1) :: letter, row(3)
  integer :: i, wrong
  wrong = 0
  do i = 1, 256
    text(i:i) = char(i - 1)
  end do
  do i = 1, 256
    letter = text(i:i)
    set = name
    call check(scan(text(i:i), name), verify(text(i:i), name))
    call check(scan(letter, other), verify(letter, other))
    set = longer
    call check(scan(letter, longer), verify(letter, longer))
    set = shorter
    call check(scan(letter, shorter), verify(letter, shorter))
    set = ends
    call check(scan(letter, ends), verify(letter, ends))
    set = 'it''s "x"'
    call check(scan(letter, 'it''s "x"'), verify(letter, 'it''s "x"'))
    set = ''
    call check(scan(letter, ''), verify(letter, ''))
  end do
  row = ['a', '-', '7']
  if (any(scan(row, name) /= [1, 0, 1]) .or. any(verify(row, name, kind=8) /= [0, 1, 0])) wrong = wrong + 1
  i = 0
  do while (verify(text(i + 98:i + 98), name) == 0)
    i = i + 1
  end do
  if (i /= 26) wrong = wrong + 1
  print '(a, i0, a)', 'letter sets: ', wrong, ' wrong'
contains
  subroutine check(in_set, not_in_set)
    integer, intent(in) :: in_set, not_in_set
    if (in_set /= index(set, letter)/max(index(set, letter), 1) .or. in_set + not_in_set /= 1) wrong = wrong + 1
  end subroutine check
end program letter_sets
