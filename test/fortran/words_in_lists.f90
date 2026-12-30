! The distance of the elements of line is loaded in the loop over the words, and the place of the first element is known before it
module word_lists
  implicit none
contains
  function find_word(line, first, last, words) result(code)
    character(len=1), intent(in) :: line(:)
    integer, intent(in) :: first, last
    character(len=*), intent(in) :: words(:)
    integer :: code, i
    code = 0
    do i = 1, size(words)
      if (is_word(line, first, last, words(i))) code = i
    end do
  end function find_word

  function is_word(line, first, last, word) result(r)
    character(len=1), intent(in) :: line(:)
    integer, intent(in) :: first, last
    character(len=*), intent(in) :: word
    logical :: r
    integer :: i
    r = .false.
    if (len_trim(word) /= last - first + 1) return
    do i = 1, len_trim(word)
      if (word(i:i) /= line(first + i - 1)) return
    end do
    r = .true.
  end function is_word
end module word_lists

program words_in_lists
  use word_lists
  implicit none
  character(len=1) :: line(20), spread_out(3, 20)
  character(len=16) :: names(5) = [character(len=16) :: 'proc', 'end', 'constant', 'load', 'i64']
  line = transfer('constant i64 1      ', line)
  spread_out = '-'
  spread_out(2, :) = line
  print *, find_word(line, 1, 8, names), find_word(line, 10, 12, names), find_word(line, 14, 14, names)
  print *, find_word(spread_out(2, :), 1, 8, names), find_word(spread_out(2, 20:1:-1), 9, 11, ['46i', 'i64'])
end program words_in_lists
